"""
router.py — OpenAI-compatible HTTP endpoints for the MLX model manager.
"""

import json
import logging
import pathlib
import sys
import time
import uuid
from collections.abc import Callable
from functools import lru_cache
from importlib import metadata
from typing import Any

import httpx
import psutil
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Security, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from . import config, events, inline_manager, metrics, process_manager

logger = logging.getLogger("mlx-serve.router")

_HTTP_CLIENT = httpx.AsyncClient(timeout=None)
_VENV_BIN = pathlib.Path(sys.executable).parent

# Maps model type -> OpenAI-style capabilities array
_TYPE_CAPABILITIES: dict[str, list[str]] = {
    "text": ["completion"],
    "vision": ["completion", "vision"],
    "embedding": ["embedding"],
    "tts": ["audio_speech"],
    "stt": ["audio_transcription"],
    "decision": ["decision"],
}


async def close_client() -> None:
    """Close the shared HTTP client. Called from app lifespan on shutdown."""
    await _HTTP_CLIENT.aclose()


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

_bearer = HTTPBearer(auto_error=False)


async def _require_auth(
    credentials: HTTPAuthorizationCredentials | None = Security(_bearer),
) -> None:
    """Enforce bearer token auth when MLX_API_KEY is set; no-op otherwise."""
    if not config.API_KEY:
        return
    if credentials is None or credentials.credentials != config.API_KEY:
        raise HTTPException(
            status_code=401,
            detail={"error": {"message": "Unauthorized", "code": 401}},
        )


router = APIRouter(dependencies=[Depends(_require_auth)])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_keep_alive(value: str | int | float | None) -> int | None:
    """
    Parse a keep_alive value into seconds.
    Accepts: 300 (int), 300.0 (float), "5m", "10s", "1h", "-1" (disable timeout).
    Returns None if value is absent or unparseable.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    value = str(value).strip()
    try:
        if value.endswith("m"):
            return int(value[:-1]) * 60
        if value.endswith("h"):
            return int(value[:-1]) * 3600
        if value.endswith("s"):
            return int(value[:-1])
        return int(value)
    except ValueError:
        return None


# Client → worker header allowlist. Everything else is dropped on purpose (cookies, Host,
# OpenWebUI's user name/email/role headers, …). The session block (C102(a), 2026-09-27) lets
# the worker's per-chat prompt cache pin a conversation on the id the client already sends:
# opencode `x-session-id`/`x-session-affinity` (+ `x-parent-session-id` on subagents),
# Claude Code `x-claude-code-session-id`, Codex CLI `session-id`, pi/OpenClaw `session_id`,
# OpenWebUI `X-OpenWebUI-Chat-Id` (ENABLE_FORWARD_USER_INFO_HEADERS), Switchyard
# `x-switchyard-session-id`, and the worker's own `X-MLX-VLM-Chat-Id`. Without these the
# worker saw only anonymous hash-chain sessions (measured 2026-09-23, stack M45).
_SESSION_HEADERS = {
    "x-mlx-vlm-chat-id",
    "x-session-id",
    "x-session-affinity",
    "x-parent-session-id",
    "x-claude-code-session-id",
    "x-openwebui-chat-id",
    "session-id",
    "session_id",
    "x-switchyard-session-id",
}
_FORWARDED_HEADERS = {"content-type", "authorization", "accept", "x-request-id"} | _SESSION_HEADERS


def _forward_headers(headers) -> dict:
    return {k: v for k, v in headers.items() if k.lower() in _FORWARDED_HEADERS}


def _model_detail(m: config.ModelConfig, cached: bool | None = None) -> dict:
    """Build the full model detail dict for a single ModelConfig."""
    entry: dict[str, Any] = {
        "id": m.name,
        "object": "model",
        "created": int(time.time()),
        "owned_by": "mlx-community",
        "type": m.type,
        "hf_path": m.hf_path,
        "capabilities": _TYPE_CAPABILITIES.get(m.type, []),
        "context_length": m.context_length,
        "max_kv_cache_size": m.max_kv_cache_size,
    }
    if cached is not None:
        entry["cached"] = cached
    return entry


def _get_memory_stats() -> dict:
    """Return unified memory pressure stats via psutil."""
    vm = psutil.virtual_memory()
    return {
        "total_gb": round(vm.total / 1_000_000_000, 1),
        "used_gb": round(vm.used / 1_000_000_000, 1),
        "available_gb": round(vm.available / 1_000_000_000, 1),
        "percent_used": vm.percent,
    }


def _scan_cached_hf_paths() -> set[str]:
    try:
        from huggingface_hub import scan_cache_dir

        return {repo.repo_id for repo in scan_cache_dir().repos}
    except Exception:
        return set()


# ---------------------------------------------------------------------------
# GET /health  (also registered at bare /health in main.py — no auth there)
# ---------------------------------------------------------------------------


@router.get("/health")
async def health() -> dict:
    """Liveness check. Returns 200 OK when the manager is running."""
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# GET /version
# ---------------------------------------------------------------------------


@router.get("/version")
async def version() -> dict:
    """Returns the mlx-serve version."""
    from . import __version__

    return {"version": __version__}


# ---------------------------------------------------------------------------
# GET /models
# ---------------------------------------------------------------------------


@router.get("/models")
async def list_models() -> dict:
    """Return all models defined in models.yaml in OpenAI format."""
    return {
        "object": "list",
        "data": [
            {
                "id": m.name,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "mlx-community",
                "capabilities": _TYPE_CAPABILITIES.get(m.type, []),
            }
            for m in config.MODELS.values()
        ],
    }


# ---------------------------------------------------------------------------
# GET /models/local  — must be registered BEFORE /models/{model_id}
# ---------------------------------------------------------------------------


@router.get("/models/local")
async def list_local_models() -> dict:
    """Return only the configured models that are present in the HuggingFace cache."""
    cached = _scan_cached_hf_paths()
    return {
        "object": "list",
        "data": [
            {
                "id": m.name,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "mlx-community",
                "capabilities": _TYPE_CAPABILITIES.get(m.type, []),
                "cached": True,
            }
            for m in config.MODELS.values()
            if m.hf_path in cached
        ],
    }


# ---------------------------------------------------------------------------
# GET /models/{model_id}
# ---------------------------------------------------------------------------


@router.get("/models/{model_id}")
async def get_model(model_id: str) -> dict:
    """Return full detail for a single configured model including cache status."""
    if model_id not in config.MODELS:
        raise HTTPException(
            status_code=404,
            detail={"error": {"message": f"Model not found: {model_id}", "code": 404}},
        )
    m = config.MODELS[model_id]
    cached_paths = _scan_cached_hf_paths()
    return _model_detail(m, cached=m.hf_path in cached_paths)


# ---------------------------------------------------------------------------
# POST /models/pull
# ---------------------------------------------------------------------------


@router.post("/models/pull")
async def pull_model(request: Request) -> StreamingResponse:
    """
    Download a model from HuggingFace. Streams progress as newline-delimited JSON.
    Body: {"model": "mlx-community/Qwen2.5-7B-Instruct-4bit"}
    """
    body = await request.json()
    hf_path: str = body.get("model", "").strip()
    if not hf_path:
        raise HTTPException(
            status_code=400, detail={"error": {"message": "model field is required"}}
        )

    hf_cli = str(_VENV_BIN / "huggingface-cli")

    async def stream():
        import asyncio

        yield json.dumps({"status": "pulling", "model": hf_path}) + "\n"
        try:
            proc = await asyncio.create_subprocess_exec(
                hf_cli,
                "download",
                hf_path,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            async for line in proc.stdout:
                text = line.decode().strip()
                if text:
                    yield json.dumps({"status": "downloading", "detail": text}) + "\n"
            await proc.wait()
            if proc.returncode == 0:
                yield json.dumps({"status": "done", "model": hf_path}) + "\n"
            else:
                yield (
                    json.dumps({"status": "error", "error": f"exit code {proc.returncode}"}) + "\n"
                )
        except Exception as exc:
            yield json.dumps({"status": "error", "error": str(exc)}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


# ---------------------------------------------------------------------------
# POST /models/load  — pre-warm a model without inference
# ---------------------------------------------------------------------------


@router.post("/models/load")
async def load_model(request: Request) -> dict:
    """
    Pre-load a model into memory without running inference.
    Useful for warming up before a known workload.
    Body: {"model": "mlx-qwen2.5-7b", "keep_alive": "30m"}
    """
    body = await request.json()
    model_name: str = body.get("model", "")

    if model_name not in config.MODELS:
        raise HTTPException(
            status_code=404,
            detail={"error": {"message": f"Model not found: {model_name}", "code": 404}},
        )

    keep_alive = _parse_keep_alive(body.get("keep_alive"))
    model_cfg = config.MODELS[model_name]

    if model_cfg.type in ("text", "vision"):
        await inline_manager.unload()
        await process_manager.ensure_model(model_name)
        if keep_alive is not None:
            process_manager.set_keep_alive(keep_alive)
    else:
        if keep_alive is not None:
            inline_manager.set_keep_alive(keep_alive)
        await process_manager.unload()
        await inline_manager.ensure_model(model_name)

    return {"model": model_name, "status": "ready"}


# ---------------------------------------------------------------------------
# POST /models/unload  — force-free memory now
# ---------------------------------------------------------------------------


@router.post("/models/unload")
async def unload_model(request: Request) -> dict:
    """
    Immediately unload the active model and free all memory.
    Body: {} or {"model": "mlx-qwen2.5-7b"}  (model name is informational)
    """
    try:
        body = await request.json()
    except Exception:
        body = {}
    model_name: str | None = body.get("model")

    await process_manager.unload()
    await inline_manager.unload()

    return {"status": "unloaded", "model": model_name}


# ---------------------------------------------------------------------------
# DELETE /models/{model_id}  — remove from HuggingFace disk cache
# ---------------------------------------------------------------------------


@router.delete("/models/{model_id}")
async def delete_model(model_id: str) -> dict:
    """
    Delete a model from the local HuggingFace cache to free disk space.
    Automatically unloads the model first if it is currently active.
    """
    if model_id not in config.MODELS:
        raise HTTPException(
            status_code=404,
            detail={"error": {"message": f"Model not found: {model_id}", "code": 404}},
        )

    model_cfg = config.MODELS[model_id]

    # Unload first if currently active — avoids file-in-use issues
    await process_manager.unload()
    await inline_manager.unload()

    try:
        from huggingface_hub import scan_cache_dir

        cache_info = scan_cache_dir()
        repos = [r for r in cache_info.repos if r.repo_id == model_cfg.hf_path]
        if not repos:
            raise HTTPException(
                status_code=404,
                detail={
                    "error": {
                        "message": f"Model '{model_id}' is not in the local HuggingFace cache"
                    }
                },
            )
        commit_hashes = [rev.commit_hash for repo in repos for rev in repo.revisions]
        strategy = cache_info.delete_revisions(*commit_hashes)
        strategy.execute()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail={"error": {"message": f"Failed to delete model: {exc}"}},
        ) from exc

    return {"deleted": model_id, "hf_path": model_cfg.hf_path}


# ---------------------------------------------------------------------------
# POST /chat/completions
# ---------------------------------------------------------------------------


def _merge_defaults(target: dict, defaults: dict) -> None:
    """Recursively fill `target` with keys from `defaults` without overwriting existing values."""
    for key, val in defaults.items():
        if isinstance(val, dict) and isinstance(target.get(key), dict):
            _merge_defaults(target[key], val)
        elif key not in target:
            target[key] = val


async def _proxy_text_generation(request: Request, backend_path: str) -> Any:
    """
    Shared proxy logic for the chat (`/v1/chat/completions`) and legacy text
    (`/v1/completions`) endpoints.

    Both endpoints behave identically — model-name validation, type gate,
    keep_alive handling, inline unload, subprocess `ensure_model` load, the
    `body["model"] = hf_path` rewrite, and streaming vs non-streaming
    forwarding. The ONLY difference is the backend target path the request is
    forwarded to (and the metrics endpoint label derived from it), so the two
    routes are thin wrappers around this coroutine.

    Args:
        backend_path: the mlx-vlm backend path to forward to, e.g.
            "/v1/chat/completions" or "/v1/completions".
    """
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(
            status_code=400, detail={"error": {"message": "Request body must be valid JSON"}}
        )

    model_name: str = body.get("model", "")
    if model_name not in config.MODELS:
        raise HTTPException(
            status_code=404,
            detail={"error": {"message": f"Model not found: {model_name}", "code": 404}},
        )

    model_cfg = config.MODELS[model_name]
    if model_cfg.type not in ("text", "vision"):
        raise HTTPException(
            status_code=404,
            detail={
                "error": {
                    "message": f"Model '{model_name}' has type '{model_cfg.type}' — use the correct endpoint",
                    "code": 404,
                }
            },
        )

    keep_alive = _parse_keep_alive(body.get("keep_alive"))

    logger.info(f"POST {backend_path} model={model_name} stream={body.get('stream', False)}")

    # Free any in-process model before loading subprocess
    await inline_manager.unload()
    request_start = time.monotonic()
    cold_start = await process_manager.ensure_model(model_name)
    if keep_alive is not None:
        process_manager.set_keep_alive(keep_alive)

    if cold_start:
        events.emit(events.EventType.REQUEST_COLD_START, model=model_name)

    # mlx_lm.server validates the model field against the one it was started with —
    # rewrite it to the HuggingFace path so the request passes through.
    body["model"] = model_cfg.hf_path

    # Per-model extra_body defaults apply to both forwarded paths (chat and legacy
    # completions); request values always win.
    if model_cfg.extra_body:
        _merge_defaults(body, model_cfg.extra_body)

    target = f"http://127.0.0.1:{config.MLX_PORT}{backend_path}"

    # The worker stays loaded until this response has ended, however it ends.
    end_request = process_manager.begin_request()
    forward = _instrumented_stream_response if body.get("stream") else _instrumented_proxy_response
    try:
        response = await forward(
            target,
            body,
            request.headers,
            model_name,
            request_start,
            cold_start,
            endpoint=backend_path,
        )
    except BaseException:
        end_request()
        raise
    if isinstance(response, _WorkerStream):
        response.on_end = end_request
    else:
        end_request()
    return response


@router.post("/chat/completions")
async def chat_completions(request: Request) -> Any:
    return await _proxy_text_generation(request, "/v1/chat/completions")


# ---------------------------------------------------------------------------
# POST /completions  (legacy OpenAI text-completions endpoint)
#
# Mirrors /chat/completions exactly (same validation, ensure_model load,
# body["model"]=hf_path rewrite, streaming/non-streaming forwarding) but
# forwards to the backend's legacy text path /v1/completions instead of
# /v1/chat/completions. Needed by clients like BFCL_v4 that drive the legacy
# text-completions API. Registered under the /v1 router prefix -> /v1/completions
# (a bare /completions alias is also added in main.py, matching the
# /status, /health, ... bare-route convention).
# ---------------------------------------------------------------------------


@router.post("/completions")
async def completions(request: Request) -> Any:
    return await _proxy_text_generation(request, "/v1/completions")


async def _instrumented_proxy_response(
    url: str,
    body: dict,
    headers,
    model_name: str,
    request_start: float,
    cold_start: bool,
    endpoint: str = "/v1/chat/completions",
) -> Any:
    """Forward non-streaming request and record metrics."""
    request_id = str(uuid.uuid4())
    resp = await _HTTP_CLIENT.post(url, json=body, headers=_forward_headers(headers))
    end = time.monotonic()

    resp_json = resp.json()

    # Extract token counts from response
    usage = resp_json.get("usage", {})
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    total_ms = (end - request_start) * 1000

    # Calculate TPS (generation time approximated as total time for non-streaming)
    tps = None
    if completion_tokens and completion_tokens > 0 and total_ms > 0:
        tps = round(completion_tokens / (total_ms / 1000), 1)

    metrics.record_request(
        metrics.RequestMetrics(
            request_id=request_id,
            model=model_name,
            endpoint=endpoint,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            started_at=request_start,
            total_duration_ms=round(total_ms, 1),
            ttft_ms=round(total_ms, 1),  # for non-streaming, TTFT = total time
            tokens_per_second=tps,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            status_code=resp.status_code,
            error=resp_json.get("error", {}).get("message") if resp.status_code >= 400 else None,
            cold_start=cold_start,
        )
    )

    return JSONResponse(content=resp_json, status_code=resp.status_code)


def _tool_text(delta: dict) -> bool:
    def has_function_text(function) -> bool:
        return isinstance(function, dict) and any(
            isinstance(function.get(key), str) and function[key].strip()
            for key in ("name", "arguments")
        )

    if has_function_text(delta.get("function_call")):
        return True
    calls = delta.get("tool_calls")
    return isinstance(calls, list) and any(
        isinstance(call, dict) and has_function_text(call.get("function")) for call in calls
    )


class _WorkerStream(StreamingResponse):
    """A worker's stream. It closes the worker's response and reports its end, also when the
    client left before the first chunk and the body iterator never ran."""

    upstream: httpx.Response | None = None
    on_end: Callable[[], None] | None = None

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                if self.upstream is not None:
                    await self.upstream.aclose()
            finally:
                if self.on_end is not None:
                    self.on_end()


async def _instrumented_stream_response(
    url: str,
    body: dict,
    headers,
    model_name: str,
    request_start: float,
    cold_start: bool,
    endpoint: str = "/v1/chat/completions",
):
    """Forward streaming request, measure TTFT, and record metrics.

    The upstream connection is opened and its status checked *before* the
    SSE response is committed, so upstream 4xx/5xx propagate to the client
    with their real status code instead of vanishing into an empty 200
    stream (which clients like OpenWebUI render as a silent blank message).
    """
    request_id = str(uuid.uuid4())
    upstream_request = _HTTP_CLIENT.build_request(
        "POST", url, json=body, headers=_forward_headers(headers)
    )
    resp = await _HTTP_CLIENT.send(upstream_request, stream=True)

    if resp.status_code >= 400:
        raw = await resp.aread()
        await resp.aclose()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = {"detail": raw.decode(errors="replace")}
        error_msg = None
        if isinstance(payload, dict):
            error_msg = payload.get("detail")
            if not error_msg:
                err = payload.get("error")
                error_msg = err.get("message") if isinstance(err, dict) else err
        if not isinstance(error_msg, str) or not error_msg:
            error_msg = raw.decode(errors="replace")[:500]
        logger.warning(
            "Upstream rejected streaming request for %s: HTTP %d — %s",
            model_name,
            resp.status_code,
            error_msg,
        )
        metrics.record_request(
            metrics.RequestMetrics(
                request_id=request_id,
                model=model_name,
                endpoint=endpoint,
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                started_at=request_start,
                total_duration_ms=round((time.monotonic() - request_start) * 1000, 1),
                status_code=resp.status_code,
                error=error_msg,
                cold_start=cold_start,
            )
        )
        return JSONResponse(content=payload, status_code=resp.status_code)

    async def generate():
        first_token_time: float | None = None
        first_meaningful_delta_time: float | None = None
        first_reasoning_delta_time: float | None = None
        first_text_delta_time: float | None = None
        first_answer_delta_time: float | None = None
        next_text_delta_gap_ms: float | None = None
        text_delta_chunks = 0
        answer_chunks = 0
        prompt_tokens_from_usage: int | None = None
        completion_tokens_from_usage: int | None = None

        try:
            async for chunk in resp.aiter_lines():
                if not chunk.startswith("data:"):
                    yield chunk + "\n"
                    continue

                received_at = time.monotonic()
                data_str = chunk[5:].strip()
                if data_str != "[DONE]":
                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        data = None
                    if isinstance(data, dict):
                        choices = data.get("choices")
                        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                            choice = choices[0]
                            delta = choice.get("delta")
                            if not isinstance(delta, dict):
                                delta = {}
                            # Keep legacy TTFT/count semantics for completion metrics.
                            content = delta.get("content")
                            if isinstance(content, str) and content:
                                if first_token_time is None:
                                    first_token_time = received_at
                                answer_chunks += 1

                            reasoning = any(
                                isinstance(delta.get(key), str) and delta[key].strip()
                                for key in ("reasoning_content", "reasoning")
                            )
                            answer = content if content is not None else choice.get("text")
                            has_answer = isinstance(answer, str) and bool(answer.strip())
                            has_text = reasoning or has_answer
                            if has_text:
                                text_delta_chunks += 1
                                if first_text_delta_time is None:
                                    first_text_delta_time = received_at
                                elif next_text_delta_gap_ms is None:
                                    next_text_delta_gap_ms = round(
                                        (received_at - first_text_delta_time) * 1000, 1
                                    )
                            if reasoning and first_reasoning_delta_time is None:
                                first_reasoning_delta_time = received_at
                            if has_answer and first_answer_delta_time is None:
                                first_answer_delta_time = received_at
                            if first_meaningful_delta_time is None and (
                                has_text or _tool_text(delta)
                            ):
                                first_meaningful_delta_time = received_at

                        usage = data.get("usage")
                        if isinstance(usage, dict):
                            prompt_tokens = usage.get("prompt_tokens")
                            completion_tokens = usage.get("completion_tokens")
                            if type(prompt_tokens) is int and prompt_tokens >= 0:
                                prompt_tokens_from_usage = prompt_tokens
                            if type(completion_tokens) is int and completion_tokens >= 0:
                                completion_tokens_from_usage = completion_tokens

                yield chunk + "\n\n"
        finally:
            await resp.aclose()

        end = time.monotonic()

        def elapsed_ms(mark: float | None) -> float | None:
            return round((mark - request_start) * 1000, 1) if mark is not None else None

        # Preserve the legacy completion-token estimate and label its source.
        final_completion = completion_tokens_from_usage
        completion_source = None
        if final_completion is not None:
            completion_source = "usage"
        elif answer_chunks:
            final_completion = answer_chunks
            completion_source = "answer_chunks_estimate"

        tps = None
        if final_completion and first_token_time is not None:
            gen_time = end - first_token_time
            if gen_time > 0:
                tps = round(final_completion / gen_time, 1)

        metrics.record_request(
            metrics.RequestMetrics(
                request_id=request_id,
                model=model_name,
                endpoint=endpoint,
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                started_at=request_start,
                total_duration_ms=round((end - request_start) * 1000, 1),
                ttft_ms=elapsed_ms(first_token_time),
                tokens_per_second=tps,
                prompt_tokens=prompt_tokens_from_usage,
                completion_tokens=final_completion,
                status_code=200,
                cold_start=cold_start,
                first_meaningful_delta_ms=elapsed_ms(first_meaningful_delta_time),
                first_reasoning_delta_ms=elapsed_ms(first_reasoning_delta_time),
                first_text_delta_ms=elapsed_ms(first_text_delta_time),
                first_answer_delta_ms=elapsed_ms(first_answer_delta_time),
                next_text_delta_gap_ms=next_text_delta_gap_ms,
                text_delta_chunks=text_delta_chunks,
                completion_tokens_source=completion_source,
            )
        )

    response = _WorkerStream(generate(), media_type="text/event-stream")
    response.upstream = resp
    return response


# ---------------------------------------------------------------------------
# POST /embeddings
# ---------------------------------------------------------------------------


@router.post("/embeddings")
async def embeddings(request: Request) -> dict:
    body = await request.json()
    model_name: str = body.get("model", "")
    input_data = body.get("input", [])

    if model_name not in config.MODELS or config.MODELS[model_name].type != "embedding":
        raise HTTPException(
            status_code=404,
            detail={"error": {"message": f"Embedding model not found: {model_name}", "code": 404}},
        )

    # Normalise input into list[dict] for mlx-embeddings:
    if isinstance(input_data, str):
        inputs = [{"text": input_data}]
    elif isinstance(input_data, list):
        inputs = [item if isinstance(item, dict) else {"text": item} for item in input_data]
    else:
        inputs = [{"text": str(input_data)}]

    keep_alive = _parse_keep_alive(body.get("keep_alive"))
    if keep_alive is not None:
        inline_manager.set_keep_alive(keep_alive)

    logger.info(f"POST /v1/embeddings model={model_name} inputs={len(inputs)}")
    request_start = time.monotonic()

    await process_manager.unload()
    vectors = await inline_manager.generate_embeddings(model_name, inputs)

    total_ms = (time.monotonic() - request_start) * 1000
    metrics.record_request(
        metrics.RequestMetrics(
            request_id=str(uuid.uuid4()),
            model=model_name,
            endpoint="/v1/embeddings",
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            started_at=request_start,
            total_duration_ms=round(total_ms, 1),
            status_code=200,
        )
    )

    return {
        "object": "list",
        "data": [
            {"object": "embedding", "index": i, "embedding": vec} for i, vec in enumerate(vectors)
        ],
        "model": model_name,
    }


# ---------------------------------------------------------------------------
# POST /audio/speech  (TTS)
# ---------------------------------------------------------------------------


@router.post("/audio/speech")
async def audio_speech(request: Request) -> Response:
    body = await request.json()
    model_name: str = body.get("model", "")
    text: str = body.get("input", "")
    speed: float = float(body.get("speed", 1.0))
    lang_code: str = body.get("language", "en")

    if not text:
        raise HTTPException(
            status_code=400, detail={"error": {"message": "input text is required"}}
        )

    if model_name not in config.MODELS or config.MODELS[model_name].type != "tts":
        raise HTTPException(
            status_code=404,
            detail={"error": {"message": f"TTS model not found: {model_name}", "code": 404}},
        )

    keep_alive = _parse_keep_alive(body.get("keep_alive"))
    if keep_alive is not None:
        inline_manager.set_keep_alive(keep_alive)

    logger.info(f"POST /v1/audio/speech model={model_name} chars={len(text)}")
    request_start = time.monotonic()

    await process_manager.unload()
    wav_bytes = await inline_manager.generate_tts(model_name, text, speed, lang_code)

    total_ms = (time.monotonic() - request_start) * 1000
    metrics.record_request(
        metrics.RequestMetrics(
            request_id=str(uuid.uuid4()),
            model=model_name,
            endpoint="/v1/audio/speech",
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            started_at=request_start,
            total_duration_ms=round(total_ms, 1),
            status_code=200,
        )
    )

    return Response(content=wav_bytes, media_type="audio/wav")


# ---------------------------------------------------------------------------
# POST /audio/transcriptions  (STT)
# ---------------------------------------------------------------------------


@router.post("/audio/transcriptions")
async def audio_transcriptions(
    file: UploadFile = File(...),
    model: str = Form(...),
    language: str | None = Form(None),
) -> dict:
    """
    Transcribe an audio file to text using an STT model.
    Accepts any audio format supported by mlx-whisper (wav, mp3, m4a, flac, etc.)
    """
    if model not in config.MODELS or config.MODELS[model].type != "stt":
        raise HTTPException(
            status_code=404,
            detail={"error": {"message": f"STT model not found: {model}", "code": 404}},
        )

    audio_bytes = await file.read()

    logger.info(f"POST /v1/audio/transcriptions model={model} size={len(audio_bytes)}")
    request_start = time.monotonic()

    await process_manager.unload()
    text = await inline_manager.generate_stt(model, audio_bytes, language or None)

    total_ms = (time.monotonic() - request_start) * 1000
    metrics.record_request(
        metrics.RequestMetrics(
            request_id=str(uuid.uuid4()),
            model=model,
            endpoint="/v1/audio/transcriptions",
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            started_at=request_start,
            total_duration_ms=round(total_ms, 1),
            status_code=200,
        )
    )

    return {"text": text}


# ---------------------------------------------------------------------------
# GET /status
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _runtime_versions() -> dict:
    versions = {}
    for key, package in (("mlx_serve", "mlx-serve"), ("mlx_vlm", "mlx-vlm"), ("mlx", "mlx")):
        try:
            versions[key] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[key] = None
    return versions


async def legacy_status() -> dict:
    return {
        "subprocess": process_manager.get_status(),
        "inline": inline_manager.get_status(),
        "memory": _get_memory_stats(),
        "metal": metrics.get_metal_memory(),
    }


@router.get("/status")
async def status(worker_only: bool = False) -> dict:
    if worker_only:
        # Read worker state without querying MLX or altering the workers.
        return {
            "subprocess": process_manager.get_status(reap=False),
            "runtime": _runtime_versions(),
        }
    return await legacy_status()


# ---------------------------------------------------------------------------
# GET /status/logs/{model_name}
# ---------------------------------------------------------------------------


@router.get("/status/logs/{model_name}")
async def model_logs(model_name: str) -> dict:
    """Return the last 100 lines of the subprocess log for the given model."""
    try:
        lines = process_manager.model_log_tail(model_name)
    except (OSError, ValueError):
        raise HTTPException(
            status_code=404,
            detail={"error": {"message": "No subprocess log available for this model."}},
        ) from None
    return {
        "model": model_name,
        "log_path": str(process_manager._LOG_DIR / f"{model_name}.log"),
        "lines": lines,
    }


# ---------------------------------------------------------------------------
# Monitoring endpoints
# ---------------------------------------------------------------------------


@router.get("/metrics")
async def get_metrics() -> dict:
    """Summary of all metrics: per-model aggregates, current memory, active model."""
    metal = metrics.get_metal_memory()
    vm = psutil.virtual_memory()
    swap = psutil.swap_memory()

    return {
        "uptime_seconds": process_manager.get_status()["uptime_seconds"],
        "models": metrics.get_aggregates(),
        "memory": {
            "ram_total_gb": round(vm.total / 1e9, 1),
            "ram_used_gb": round(vm.used / 1e9, 1),
            "ram_available_gb": round(vm.available / 1e9, 1),
            "ram_percent": vm.percent,
            "swap_used_gb": round(swap.used / 1e9, 2),
            "metal_active_mb": metal.get("active_mb"),
            "metal_peak_mb": metal.get("peak_mb"),
            "metal_cache_mb": metal.get("cache_mb"),
        },
        "pressure": metrics.check_memory_pressure(),
        "active_subprocess_model": process_manager.get_active_model_name(),
        "active_inline_model": inline_manager.get_active_model_name(),
    }


@router.get("/metrics/requests")
async def get_request_metrics(model: str | None = None, last_n: int = 50) -> dict:
    """Recent request history with TTFT, TPS, duration."""
    return {"requests": metrics.get_request_history(model=model, last_n=last_n)}


@router.get("/metrics/memory")
async def get_memory_snapshot() -> dict:
    """Current memory snapshot: RAM + Metal + subprocess RSS."""
    return metrics.get_current_memory()


@router.get("/metrics/memory/timeline")
async def get_memory_timeline(last_n: int = 60) -> dict:
    """Memory history over time (sampled every 10s)."""
    return {"snapshots": metrics.get_memory_timeline(last_n=last_n)}


# ---------------------------------------------------------------------------
# POST /systemone  (Laya typed decision models; /decisions = deprecated alias)
# ---------------------------------------------------------------------------


@router.post("/systemone")
@router.post("/decisions", deprecated=True)
async def systemone(request: Request) -> dict:
    """
    Run a typed decision (Laya) model.

    Served at POST /v1/systemone. POST /v1/decisions is a deprecated alias
    (same handler) kept for existing callers.

    Body:
      model: str  — model name from models.yaml
      state: str | dict | list  — the input context (text, JSON object, or conversation list)
      questions: dict  — typed questions following Laya schema:
          {
            "question_name": {
              "type": "choice" | "score" | "noul",
              "instructions": "...",
              "criteria": ...  # passed through to laya_mlx unchanged
            }
          }
      criteria (as accepted by laya_mlx 0.2.0 agent.py): choice = dict
          {"<key>": "<text>"} (System One wire) or list of unique strings
          (converted to a dict with no descriptions); score = non-empty list;
          noul = dict {"false": "...", "true": "..."}.
      keep_alive: str | null  — optional inactivity override

    Returns the full Laya result dict including answers, probabilities, and token usage.
    """
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(
            status_code=400, detail={"error": {"message": "Request body must be valid JSON"}}
        )

    model_name: str = body.get("model", "")
    if model_name not in config.MODELS or config.MODELS[model_name].type != "decision":
        raise HTTPException(
            status_code=404,
            detail={
                "error": {
                    "message": f"Decision model not found: {model_name}",
                    "code": 404,
                }
            },
        )

    state = body.get("state")
    if state is None:
        raise HTTPException(
            status_code=400,
            detail={"error": {"message": "'state' field is required", "code": 400}},
        )

    questions = body.get("questions")
    if not questions or not isinstance(questions, dict):
        raise HTTPException(
            status_code=400,
            detail={
                "error": {"message": "'questions' field must be a non-empty dict", "code": 400}
            },
        )

    keep_alive = _parse_keep_alive(body.get("keep_alive"))
    if keep_alive is not None:
        inline_manager.set_keep_alive(keep_alive)

    logger.info(
        f"POST /v1/systemone model={model_name} state_len={len(str(state))} questions={len(questions)}"
    )
    request_start = time.monotonic()

    await process_manager.unload()
    result = await inline_manager.generate_decision(model_name, state, questions)

    total_ms = (time.monotonic() - request_start) * 1000
    metrics.record_request(
        metrics.RequestMetrics(
            request_id=str(uuid.uuid4()),
            model=model_name,
            endpoint="/v1/systemone",
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            started_at=request_start,
            total_duration_ms=round(total_ms, 1),
            status_code=200,
        )
    )

    return {
        "object": "decision",
        "model": model_name,
        **result,
    }


@router.get("/events")
async def get_events(
    model: str | None = None,
    type: str | None = None,
    last_n: int = 100,
) -> dict:
    """Lifecycle events: model loads, failures, switches, memory pressure."""
    return {"events": events.get_events(model=model, event_type=type, last_n=last_n)}


@router.get("/dashboard")
async def dashboard() -> dict:
    """Everything in one call: status, metrics summary, recent events."""
    metal = metrics.get_metal_memory()
    vm = psutil.virtual_memory()

    return {
        "status": {
            "subprocess": process_manager.get_status(),
            "inline": inline_manager.get_status(),
        },
        "memory": {
            "ram_used_gb": round(vm.used / 1e9, 1),
            "ram_available_gb": round(vm.available / 1e9, 1),
            "ram_percent": vm.percent,
            "metal_active_mb": metal.get("active_mb"),
            "metal_peak_mb": metal.get("peak_mb"),
            "pressure": metrics.check_memory_pressure(),
        },
        "metrics_summary": metrics.get_aggregates(),
        "recent_requests": metrics.get_request_history(last_n=5),
        "recent_events": events.get_events(last_n=10),
        "memory_timeline": metrics.get_memory_timeline(last_n=12),
    }
