"""Managed readiness at the subprocess and HTTP boundaries, with no worker I/O."""

import asyncio
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI, HTTPException

pytestmark = pytest.mark.asyncio

KEY_ENV = "MLX_VLM_SERVER_API_KEY"
LAUNCH_ENV = "MLX_VLM_WORKER_LAUNCH_ID"
LAUNCH_HEADER = "X-MLX-Worker-Launch"
BEARER = "fixture-worker-key"
INHERITED_LAUNCH = "a" * 32
VISION = "test-vision-model"
TEXT = "test-text-model"
BASE_URL = "http://127.0.0.1:18091"


class Worker:
    def __init__(self, pid, launch_id, stderr):
        self.pid = pid
        self.launch_id = launch_id
        self.stderr = stderr
        self.returncode = None

    def poll(self):
        return self.returncode

    def terminate(self):
        if self.returncode is None:
            self.returncode = -15

    def wait(self):
        return self.returncode

    def reply(self):
        headers = {} if self.launch_id is None else {LAUNCH_HEADER: self.launch_id}
        return httpx.Response(204, headers=headers)


@pytest_asyncio.fixture
async def manager(monkeypatch, tmp_config, tmp_path):
    rig = SimpleNamespace(now=100.0, children=[], requests=[], tasks=[], events=[], spawn_checks=[])
    real_client = httpx.AsyncClient

    def client_factory(*args, **kwargs):
        async def receive(request):
            endpoint = {
                f"{BASE_URL}/health": "health",
                f"{BASE_URL}/_mlx_ready": "readiness",
            }.get(str(request.url), "unexpected")
            rig.requests.append(
                (request.method, endpoint, "authorization" not in request.headers, client.trust_env)
            )
            return await rig.respond(request, endpoint)

        client = real_client(*args, **{**kwargs, "transport": httpx.MockTransport(receive)})
        return client

    monkeypatch.setattr(httpx, "AsyncClient", client_factory)
    for key in (KEY_ENV, LAUNCH_ENV, "SABLE_MTP_VERIFY_PREFERENCE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:1234")
    monkeypatch.delenv("NO_PROXY", raising=False)

    # Isolate state across tests, while running the real launcher and poll task.
    name = "mlx_serve._process_manager_for_readiness_test"
    source = importlib.util.find_spec("mlx_serve.process_manager").origin
    spec = importlib.util.spec_from_file_location(name, source)
    pm = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, pm)
    spec.loader.exec_module(pm)
    rig.pm = pm
    cfg = pm.config
    monkeypatch.setattr(
        cfg,
        "MODELS",
        {
            VISION: cfg.ModelConfig(name=VISION, type="vision", hf_path="fixture/vision"),
            TEXT: cfg.ModelConfig(name=TEXT, type="text", hf_path="fixture/text"),
        },
    )
    monkeypatch.setattr(cfg, "MLX_PORT", 18091)
    monkeypatch.setattr(cfg, "STARTUP_TIMEOUT", 10)
    pm._LOG_DIR = tmp_path / "workers"
    pm._MLX_VLM_SERVER = pm._MLX_LM_SERVER = Path(sys.executable)
    pm._is_model_cached = lambda cfg: True

    pm.time = SimpleNamespace(monotonic=lambda: rig.now, time=lambda: rig.now)
    monkeypatch.setattr(pm.events, "emit", lambda event, **kw: rig.events.append((event, kw)))
    snapshot = SimpleNamespace(
        ram_used_gb=1, ram_available_gb=8, subprocess_rss_mb=10, metal_active_mb=None
    )
    monkeypatch.setattr(pm.metrics, "take_memory_snapshot", lambda **kw: snapshot)

    def popen(argv, *, stderr, env=None, **kwargs):
        effective_env = os.environ if env is None else env
        launch_id = effective_env.get(LAUNCH_ENV)
        rig.spawn_checks.append(
            (
                effective_env.get(KEY_ENV) == BEARER,
                all(BEARER not in arg and (not launch_id or launch_id not in arg) for arg in argv),
            )
        )
        child = Worker(100 + len(rig.children), launch_id, stderr)
        rig.children.append(child)
        return child

    pm.subprocess = SimpleNamespace(Popen=popen, DEVNULL=pm.subprocess.DEVNULL)

    def start_poll(coro):
        task = asyncio.create_task(coro)
        rig.tasks.append(task)
        return task

    async def advance(seconds):
        rig.now += seconds
        await asyncio.sleep(0)

    pm.asyncio = SimpleNamespace(**vars(asyncio))
    pm.asyncio.create_task = start_poll
    pm.asyncio.sleep = advance
    try:
        yield rig
    finally:
        for task in rig.tasks:
            task.cancel()
        await asyncio.gather(*rig.tasks, return_exceptions=True)
        await pm.unload()


async def outcome(rig, model=VISION):
    try:
        return await asyncio.wait_for(rig.pm.ensure_model(model), timeout=5)
    except HTTPException as exc:
        return exc.status_code


@pytest.mark.parametrize(
    ("model", "vlm_bearer"),
    [(VISION, False), (TEXT, False), (TEXT, True)],
    ids=["keyless-vision", "keyless-text", "text-with-vlm-bearer"],
)
async def test_legacy_workers_still_poll_get_health(manager, monkeypatch, model, vlm_bearer):
    if vlm_bearer:
        monkeypatch.setenv(KEY_ENV, BEARER)

    async def respond(request, endpoint):
        if request.method == "GET" and endpoint == "health" and len(manager.requests) == 2:
            return httpx.Response(200)
        return httpx.Response(503)

    manager.respond = respond
    assert await outcome(manager, model) is True
    assert [probe[:3] for probe in manager.requests] == [("GET", "health", True)] * 2
    assert manager.pm.get_status()["state"] == "ready"


async def test_protected_poll_waits_for_exact_status_and_matching_identity(manager, monkeypatch):
    monkeypatch.setenv(KEY_ENV, BEARER)
    # Deliberately send a matching header even on wrong statuses. A client that
    # follows the redirect would get a valid-looking reply from another origin.
    replies = iter([404, 204, 204, 200, 503, 302, 204])
    states = []

    async def respond(request, endpoint):
        if endpoint == "health":
            return httpx.Response(401)
        child = manager.children[-1]
        if endpoint == "unexpected":
            return child.reply()
        states.append(manager.pm.get_status()["state"])
        response = child.reply()
        index = len(states)
        status = next(replies, 503)
        if index == 2:
            response.headers.pop(LAUNCH_HEADER, None)
        elif index == 3:
            response.headers[LAUNCH_HEADER] = INHERITED_LAUNCH
        elif index == 6:
            response.headers["location"] = "http://foreign.invalid/_mlx_ready"
        # A parent environment change while the probe is in flight cannot
        # change the identity of the child already launched.
        monkeypatch.setenv(LAUNCH_ENV, INHERITED_LAUNCH)
        return httpx.Response(status, headers=response.headers)

    monkeypatch.setattr(manager.pm.config, "STARTUP_TIMEOUT", 20)
    manager.respond = respond
    result = await outcome(manager)
    assert manager.requests == [("HEAD", "readiness", True, False)] * 7
    assert states == ["loading"] * 7
    assert result is True
    assert manager.pm.get_status()["state"] == "ready"


async def test_unverified_responses_keep_existing_startup_deadline(manager, monkeypatch):
    monkeypatch.setenv(KEY_ENV, BEARER)

    async def respond(request, endpoint):
        return httpx.Response(204, headers={LAUNCH_HEADER: INHERITED_LAUNCH})

    manager.respond = respond
    assert await outcome(manager) == 503
    assert manager.now == 110.0
    assert manager.pm.get_status(reap=False)["failure_reason"] == "startup_timeout"
    assert any(event == manager.pm.events.EventType.MODEL_FAILED for event, _ in manager.events)
    assert set(manager.requests) == {("HEAD", "readiness", True, False)}


async def test_actual_retry_spawn_replaces_inherited_identity_and_rejects_old_one(
    manager, monkeypatch, caplog
):
    monkeypatch.setenv(KEY_ENV, BEARER)
    monkeypatch.setenv(LAUNCH_ENV, INHERITED_LAUNCH)
    monkeypatch.setenv("SABLE_MTP_VERIFY_PREFERENCE", "joint-first")
    model = manager.pm.config.MODELS[VISION]
    model.draft_kind = "mtp"
    model.mtp_verify_scan = "joint_v1"
    caplog.set_level("INFO", logger="mlx-serve.process")
    retry_probes = []

    async def respond(request, endpoint):
        child = manager.children[-1]
        if len(manager.children) == 1:
            child.stderr.write("SABLE_MTP_VERIFY_PROBE_TIMEOUT\n")
            child.stderr.flush()
            child.returncode = 76
            return httpx.Response(503)
        retry_probes.append(manager.pm.get_status()["state"])
        if endpoint != "readiness":
            return httpx.Response(401)
        if len(retry_probes) == 1:
            return manager.children[0].reply()
        return child.reply()

    manager.respond = respond
    result = await outcome(manager)
    assert len(manager.children) == 2
    first, retry = (child.launch_id for child in manager.children)
    both_valid = all(re.fullmatch(r"[0-9a-f]{32}", value or "") for value in (first, retry))
    assert both_valid, "each actual protected spawn must receive a launch identifier"
    replaced_inherited = INHERITED_LAUNCH not in (first, retry)
    assert replaced_inherited, "a protected child received the parent's inherited identifier"
    distinct = first != retry
    assert distinct, "the retry reused its predecessor's identifier"
    assert manager.spawn_checks == [(True, True)] * 2
    captured = caplog.text + repr(manager.events)
    leaked = any(value in captured for value in (first, retry, BEARER))
    assert not leaked, "a key or launch identifier was logged"
    assert manager.requests == [("HEAD", "readiness", True, False)] * 3
    assert retry_probes == ["loading", "loading"]
    assert result is True
    assert manager.pm.get_status()["pid"] == manager.children[-1].pid


async def test_child_exit_during_successful_probe_keeps_crash_diagnosis(manager, monkeypatch):
    monkeypatch.setenv(KEY_ENV, BEARER)

    async def respond(request, endpoint):
        child = manager.children[-1]
        child.returncode = 43
        return child.reply() if endpoint == "readiness" else httpx.Response(200)

    manager.respond = respond
    assert await outcome(manager) == 503
    assert len(manager.requests) == 1
    assert manager.pm.get_status(reap=False)["failure_reason"] == "process_crash"
    failures = [kw["detail"] for event, kw in manager.events if event.value == "model.failed"]
    assert [detail["exit_code"] for detail in failures] == [43]
    assert not any(event.value == "model.ready" for event, _ in manager.events)


async def test_late_reply_from_replaced_child_does_not_complete_replacement(manager, monkeypatch):
    monkeypatch.setenv(KEY_ENV, BEARER)
    started = [asyncio.Event(), asyncio.Event()]
    release = [asyncio.Event(), asyncio.Event()]

    async def respond(request, endpoint):
        child = manager.children[-1]
        index = len(manager.children) - 1
        started[index].set()
        await release[index].wait()
        return child.reply() if endpoint == "readiness" else httpx.Response(200)

    manager.respond = respond
    old = asyncio.create_task(outcome(manager))
    new = None
    try:
        await asyncio.wait_for(started[0].wait(), timeout=5)
        new = asyncio.create_task(outcome(manager, TEXT))
        await asyncio.wait_for(started[1].wait(), timeout=5)
        release[0].set()
        await asyncio.wait_for(manager.tasks[0], timeout=5)
        status = manager.pm.get_status()
        assert (status["active_model"], status["state"], status["pid"]) == (
            TEXT,
            "loading",
            manager.children[1].pid,
        )
        assert not new.done()
        release[1].set()
        assert await new is True
        assert await old == 503
    finally:
        for waiter in (old, new):
            if waiter is not None and not waiter.done():
                waiter.cancel()
                await asyncio.gather(waiter, return_exceptions=True)


@pytest.mark.parametrize("route", ["/v1/chat/completions", "/v1/completions"])
async def test_inference_proxy_retains_url_and_bearer(monkeypatch, tmp_config, route):
    from mlx_serve import router as proxy

    cfg = proxy.config
    model = cfg.ModelConfig(name=VISION, type="vision", hf_path="fixture/vision")
    monkeypatch.setattr(cfg, "MODELS", {VISION: model})
    monkeypatch.setattr(cfg, "MLX_PORT", 18091)
    monkeypatch.setattr(cfg, "API_KEY", BEARER)
    monkeypatch.setattr(proxy.process_manager, "ensure_model", AsyncMock(return_value=False))
    monkeypatch.setattr(proxy.inline_manager, "unload", AsyncMock())
    monkeypatch.setattr(proxy.metrics, "record_request", lambda request: None)
    monkeypatch.setenv(KEY_ENV, BEARER)

    calls = []

    def backend(request):
        calls.append(
            (
                request.method,
                str(request.url) == BASE_URL + route,
                request.headers.get("authorization") == f"Bearer {BEARER}",
                json.loads(request.content)["model"] == model.hf_path,
            )
        )
        return httpx.Response(200, json={"choices": [{"text": "fixture reply"}]})

    app = FastAPI()
    app.include_router(proxy.router, prefix="/v1")
    prompt = (
        {"messages": [{"role": "user", "content": "Hi"}]}
        if route.endswith("/chat/completions")
        else {"prompt": "Hi"}
    )
    payload = {"model": VISION, **prompt}
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(backend)) as upstream,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        monkeypatch.setattr(proxy, "_HTTP_CLIENT", upstream)
        assert (await client.post(route, json=payload)).status_code == 401
        wrong = await client.post(
            route, json=payload, headers={"authorization": "Bearer fixture-wrong-key"}
        )
        assert wrong.status_code == 401
        response = await client.post(
            route, json=payload, headers={"authorization": f"Bearer {BEARER}"}
        )
    assert response.status_code == 200
    assert response.json() == {"choices": [{"text": "fixture reply"}]}
    assert calls == [("POST", True, True, True)]
