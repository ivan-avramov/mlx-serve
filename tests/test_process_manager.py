"""Tests for subprocess command construction, and for process_manager lifecycle
logic: failure cooldown and download-aware startup timeout.

The lifecycle tests exercise the pure decision helpers plus ensure_model/
_switch_model behavior, without spawning real MLX subprocesses.
"""

import importlib
import json
import os
import time
from pathlib import Path

import pytest
from fastapi import HTTPException

from mlx_serve import process_manager as pm
from mlx_serve.config import ModelConfig


def test_build_command_emits_generation_defaults_json(monkeypatch):
    """generation_defaults is forwarded as one opaque --generation-defaults JSON arg.

    mlx-serve does not enumerate the keys — it round-trips the whole dict, so a new
    generation param needs no mlx-serve change. enable_thinking now lives inside the
    block (no dedicated --enable-thinking flag)."""
    # Bypass the executable-exists guard so the test runs without mlx-vlm installed.
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))

    defaults = {"temperature": 0.3, "top_p": 0.95, "top_k": 20, "enable_thinking": True}
    cfg = ModelConfig(name="t", type="vision", hf_path="x", generation_defaults=defaults)
    cmd = pm._build_command(cfg)

    assert json.loads(cmd[cmd.index("--generation-defaults") + 1]) == defaults
    # enable_thinking is no longer its own flag — it travels inside the block.
    assert "--enable-thinking" not in cmd


def test_build_command_omits_generation_defaults_when_empty(monkeypatch):
    """No generation_defaults -> no --generation-defaults flag (and no --enable-thinking)."""
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))

    cmd = pm._build_command(ModelConfig(name="t", type="vision", hf_path="x"))
    assert "--generation-defaults" not in cmd
    assert "--enable-thinking" not in cmd


def test_build_command_emits_suffix_draft_flags(monkeypatch):
    """draft_kind + suffix knobs are threaded to the mlx-vlm server CLI."""
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))

    cfg = ModelConfig(
        name="t",
        type="vision",
        hf_path="x",
        draft_kind="suffix",
        draft_block_size=16,
        suffix_min_match=2,
        draft_cooldown=3,
    )
    cmd = pm._build_command(cfg)

    assert cmd[cmd.index("--draft-kind") + 1] == "suffix"
    assert cmd[cmd.index("--draft-block-size") + 1] == "16"
    assert cmd[cmd.index("--suffix-min-match") + 1] == "2"
    assert cmd[cmd.index("--draft-cooldown") + 1] == "3"


def test_build_command_omits_draft_flags_by_default(monkeypatch):
    """No draft_kind -> no draft flags (and cooldown=0 -> omitted)."""
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))

    cmd = pm._build_command(ModelConfig(name="t", type="vision", hf_path="x"))
    assert "--draft-kind" not in cmd
    assert "--draft-cooldown" not in cmd

    # cooldown is opt-in even when suffix is on
    cmd2 = pm._build_command(ModelConfig(name="t", type="vision", hf_path="x", draft_kind="suffix"))
    assert "--draft-kind" in cmd2
    assert "--draft-cooldown" not in cmd2


def test_kv_prealloc_tokens_emitted_for_vision(monkeypatch):
    """--kv-prealloc-tokens is emitted for vision workers when kv_prealloc_tokens > 0."""
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))

    cfg = ModelConfig(
        name="m", type="vision", hf_path="x", max_kv_cache_size=262144, kv_prealloc_tokens=262144
    )
    cmd = pm._build_command(cfg)
    assert "--kv-prealloc-tokens" in cmd
    assert cmd[cmd.index("--kv-prealloc-tokens") + 1] == "262144"


def test_kv_prealloc_tokens_omitted_when_zero_or_non_vision(monkeypatch):
    """No --kv-prealloc-tokens when unset, and never for non-vision (text) workers."""
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))
    monkeypatch.setattr(pm, "_MLX_LM_SERVER", Path("/"))

    cmd = pm._build_command(ModelConfig(name="m", type="vision", hf_path="x"))
    assert "--kv-prealloc-tokens" not in cmd

    cmd2 = pm._build_command(
        ModelConfig(name="m", type="text", hf_path="x", kv_prealloc_tokens=8192)
    )
    assert "--kv-prealloc-tokens" not in cmd2


def test_build_command_emits_kv_quant_mode(monkeypatch):
    """--kv-quant-mode is emitted iff ModelConfig.kv_quant_mode is set."""
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))

    on = ModelConfig(
        name="t",
        type="vision",
        hf_path="x",
        kv_bits=3,
        kv_quant_scheme="turboquant",
        kv_quant_mode="prod",
    )
    off = ModelConfig(
        name="t", type="vision", hf_path="x", kv_bits=3, kv_quant_scheme="turboquant"
    )  # mode unset

    cmd_on = pm._build_command(on)
    assert cmd_on[cmd_on.index("--kv-quant-mode") + 1] == "prod"
    assert "--kv-quant-mode" not in pm._build_command(off)


def test_build_command_emits_moe_expand(monkeypatch):
    """moe_expand is forwarded as --moe-expand <str> for both text and vision workers."""
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))
    monkeypatch.setattr(pm, "_MLX_LM_SERVER", Path("/"))

    vision_cfg = ModelConfig(name="t", type="vision", hf_path="x", moe_expand="27-39:20:0.8:0.5")
    cmd = pm._build_command(vision_cfg)
    assert cmd[cmd.index("--moe-expand") + 1] == "27-39:20:0.8:0.5"

    text_cfg = ModelConfig(name="t", type="text", hf_path="x", moe_expand="27-39:20:0.8:0.5")
    cmd2 = pm._build_command(text_cfg)
    assert cmd2[cmd2.index("--moe-expand") + 1] == "27-39:20:0.8:0.5"


def test_build_command_omits_moe_expand_when_empty(monkeypatch):
    """No moe_expand -> no --moe-expand flag."""
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))
    monkeypatch.setattr(pm, "_MLX_LM_SERVER", Path("/"))

    assert "--moe-expand" not in pm._build_command(
        ModelConfig(name="t", type="vision", hf_path="x")
    )
    assert "--moe-expand" not in pm._build_command(ModelConfig(name="t", type="text", hf_path="x"))


@pytest.fixture()
def reloaded_pm(tmp_config, log_dir):
    """Reload config + process_manager against the temp config, fresh state."""
    import mlx_serve.config

    importlib.reload(mlx_serve.config)
    import mlx_serve.events as events

    events.configure(log_dir)

    import mlx_serve.process_manager as process_manager

    importlib.reload(process_manager)
    return process_manager


# ---------------------------------------------------------------------------
# Bug 2 — failure cooldown / circuit breaker
# ---------------------------------------------------------------------------


def test_failure_cooldown_blocks_recent_failure(reloaded_pm):
    reloaded_pm._record_failure("test-text-model", "startup_timeout")
    assert reloaded_pm._failure_cooldown_remaining("test-text-model") > 0


def test_failure_cooldown_expires_after_window(reloaded_pm):
    reloaded_pm._record_failure("test-text-model", "startup_timeout")
    # Pretend the failure happened a full cooldown ago.
    reloaded_pm._last_failure_at = time.monotonic() - (reloaded_pm.config.FAILURE_COOLDOWN + 1)
    assert reloaded_pm._failure_cooldown_remaining("test-text-model") == 0


def test_failure_cooldown_only_affects_failed_model(reloaded_pm):
    reloaded_pm._record_failure("test-text-model", "startup_timeout")
    assert reloaded_pm._failure_cooldown_remaining("test-vision-model") == 0


def test_clear_failure_resets_cooldown(reloaded_pm):
    reloaded_pm._record_failure("test-text-model", "startup_timeout")
    reloaded_pm._clear_failure()
    assert reloaded_pm._failure_cooldown_remaining("test-text-model") == 0


@pytest.mark.asyncio
async def test_ensure_model_short_circuits_during_cooldown(reloaded_pm, monkeypatch):
    """A request for a recently-failed model returns 503 immediately and
    does NOT spawn another subprocess (the infinite-respawn bug)."""
    spawned = False

    async def fake_switch(model_name):
        nonlocal spawned
        spawned = True

    monkeypatch.setattr(reloaded_pm, "_switch_model", fake_switch)
    reloaded_pm._record_failure("test-text-model", "startup_timeout")

    with pytest.raises(HTTPException) as exc:
        await reloaded_pm.ensure_model("test-text-model")

    assert exc.value.status_code == 503
    assert spawned is False


# ---------------------------------------------------------------------------
# Bug 1 — download-aware readiness timeout + downloading state/event
# ---------------------------------------------------------------------------


def test_readiness_timeout_uses_download_timeout_when_not_cached(reloaded_pm, monkeypatch):
    monkeypatch.setattr(reloaded_pm, "_is_model_cached", lambda cfg: False)
    cfg = reloaded_pm.config.MODELS["test-text-model"]
    assert reloaded_pm._readiness_timeout(cfg) == reloaded_pm.config.DOWNLOAD_TIMEOUT


def test_readiness_timeout_uses_startup_timeout_when_cached(reloaded_pm, monkeypatch):
    monkeypatch.setattr(reloaded_pm, "_is_model_cached", lambda cfg: True)
    cfg = reloaded_pm.config.MODELS["test-text-model"]
    assert reloaded_pm._readiness_timeout(cfg) == reloaded_pm.config.STARTUP_TIMEOUT


def test_diagnose_failure_reports_actual_timeout(reloaded_pm):
    """On a startup/download timeout, the reported timeout_seconds reflects the
    deadline actually used, not the bare STARTUP_TIMEOUT."""

    class StillRunning:
        returncode = None

        def poll(self):
            return None  # process alive -> this is a timeout, not a crash

    reloaded_pm._process = StillRunning()
    detail = reloaded_pm._diagnose_failure(timeout_seconds=reloaded_pm.config.DOWNLOAD_TIMEOUT)
    assert detail["reason"] == "startup_timeout"
    assert detail["timeout_seconds"] == reloaded_pm.config.DOWNLOAD_TIMEOUT


@pytest.mark.asyncio
async def test_switch_emits_downloading_event_when_not_cached(reloaded_pm, monkeypatch):
    """When a model isn't cached, the switch enters DOWNLOADING and emits a
    model.downloading event so the hang is visible to the user."""
    import mlx_serve.events as events

    monkeypatch.setattr(reloaded_pm, "_is_model_cached", lambda cfg: False)
    monkeypatch.setattr(reloaded_pm, "_MLX_LM_SERVER", Path("/"))

    class FakeProc:
        pid = 4321

        def poll(self):
            return None

    monkeypatch.setattr(reloaded_pm.subprocess, "Popen", lambda *a, **k: FakeProc())
    # Don't run the real health loop (would poll a nonexistent server).
    monkeypatch.setattr(reloaded_pm.asyncio, "create_task", lambda coro: coro.close())

    await reloaded_pm._switch_model("test-text-model")

    downloading = events.get_events(event_type="model.downloading")
    assert any(e["model"] == "test-text-model" for e in downloading)
    assert reloaded_pm._state == reloaded_pm.ModelState.DOWNLOADING


@pytest.mark.parametrize("setting,expected", [(True, "on"), (False, "off")])
def test_cache_session_shrink_forwards_explicit_policy(monkeypatch, setting, expected):
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))
    # The explicit per-model flag overrides the opposite inherited worker default.
    inherited = "off" if setting else "on"
    monkeypatch.setenv("MLX_VLM_SESSION_SHRINK_ON_RETIRE", inherited)
    model = ModelConfig(
        name="configured", type="vision", hf_path="local-model", cache_session_shrink=setting
    )
    command = pm._build_command(model)
    assert command.count("--cache-session-shrink") == 1
    assert command[command.index("--cache-session-shrink") + 1] == expected
    assert os.environ["MLX_VLM_SESSION_SHRINK_ON_RETIRE"] == inherited


def test_unset_cache_session_shrink_leaves_worker_default(monkeypatch):
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))
    monkeypatch.setenv("MLX_VLM_SESSION_SHRINK_ON_RETIRE", "on")
    model = ModelConfig(name="unchanged", type="vision", hf_path="local-model")
    assert "--cache-session-shrink" not in pm._build_command(model)


# --- M57 attention_policy -------------------------------------------------------------------

_GOLDEN_VISION_KW = dict(
    name="g",
    type="vision",
    hf_path="org/m",
    context_length=262144,
    max_kv_cache_size=262144,
    kv_prealloc_tokens=262144,
    cache_session_shrink=True,
    draft_kind="mtp",
    draft_model="/d",
    prefill_step_size=512,
)
_GOLDEN_VISION_CMD = [
    "/", "--model", "org/m", "--host", "127.0.0.1", "--port", "{port}",
    "--max-tokens", "262144", "--max-kv-size", "262144", "--kv-prealloc-tokens", "262144",
    "--cache-session-shrink", "on", "--prefill-step-size", "512",
    "--draft-kind", "mtp", "--draft-model", "/d",
    "--quantized-kv-start", "0", "--memory-limit-frac", "0.85",
]  # fmt: skip


def _golden_vision_cmd():
    # The worker port comes from the environment-derived config; everything else is literal.
    return [str(pm.config.MLX_PORT) if a == "{port}" else a for a in _GOLDEN_VISION_CMD]


@pytest.mark.parametrize("extra", [{}, {"attention_policy": ""}, {"attention_policy": "auto"}])
def test_attention_policy_default_command_is_byte_identical(monkeypatch, extra):
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))
    cmd = pm._build_command(ModelConfig(**_GOLDEN_VISION_KW, **extra))
    assert cmd == _golden_vision_cmd()


def test_attention_policy_fused_v1_emitted_for_vision(monkeypatch):
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))
    cmd = pm._build_command(ModelConfig(**_GOLDEN_VISION_KW, attention_policy="fused_v1"))
    assert cmd.count("--attention-policy") == 1
    assert cmd[cmd.index("--attention-policy") + 1] == "fused_v1"
    cmd.remove("--attention-policy")
    cmd.remove("fused_v1")
    assert cmd == _golden_vision_cmd()


def test_attention_policy_not_emitted_for_text(monkeypatch):
    monkeypatch.setattr(pm, "_MLX_LM_SERVER", Path("/"))
    model = ModelConfig(name="t", type="text", hf_path="x", attention_policy="auto")
    assert "--attention-policy" not in pm._build_command(model)


@pytest.mark.parametrize(
    "extra", [{}, {"lazy_prompt_embeddings": None}, {"lazy_prompt_embeddings": False}]
)
def test_lazy_prompt_embeddings_default_command_is_byte_identical(monkeypatch, extra):
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))
    cmd = pm._build_command(ModelConfig(**_GOLDEN_VISION_KW, **extra))
    assert cmd == _golden_vision_cmd()


def test_lazy_prompt_embeddings_true_emits_bare_flag_for_vision(monkeypatch):
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))
    cmd = pm._build_command(ModelConfig(**_GOLDEN_VISION_KW, lazy_prompt_embeddings=True))
    assert cmd.count("--lazy-prompt-embeddings") == 1
    cmd.remove("--lazy-prompt-embeddings")
    assert cmd == _golden_vision_cmd()


# --- M58 mtp_verify_scan / mtp_verify_ab -----------------------------------------------------


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"mtp_verify_scan": ""},
        {"mtp_verify_scan": "per_query"},
        {"mtp_verify_ab": False},
    ],
)
def test_mtp_verify_scan_default_command_is_byte_identical(monkeypatch, extra):
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))
    cmd = pm._build_command(ModelConfig(**_GOLDEN_VISION_KW, **extra))
    assert cmd == _golden_vision_cmd()


def test_mtp_verify_scan_joint_v1_emitted_for_vision(monkeypatch):
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))
    cmd = pm._build_command(ModelConfig(**_GOLDEN_VISION_KW, mtp_verify_scan="joint_v1"))
    assert cmd.count("--mtp-verify-scan") == 1
    assert cmd[cmd.index("--mtp-verify-scan") + 1] == "joint_v1"
    assert "--mtp-verify-ab" not in cmd
    cmd.remove("--mtp-verify-scan")
    cmd.remove("joint_v1")
    assert cmd == _golden_vision_cmd()


def test_mtp_verify_ab_emitted_only_with_joint_v1(monkeypatch):
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))
    cmd = pm._build_command(
        ModelConfig(**_GOLDEN_VISION_KW, mtp_verify_scan="joint_v1", mtp_verify_ab=True)
    )
    assert cmd.count("--mtp-verify-ab") == 1
    cmd = [a for a in cmd if a not in ("--mtp-verify-scan", "joint_v1", "--mtp-verify-ab")]
    assert cmd == _golden_vision_cmd()


def test_mtp_verify_scan_not_emitted_for_text(monkeypatch):
    monkeypatch.setattr(pm, "_MLX_LM_SERVER", Path("/"))
    model = ModelConfig(name="t", type="text", hf_path="x", mtp_verify_scan="per_query")
    assert "--mtp-verify-scan" not in pm._build_command(model)


def test_build_command_uses_max_kv_size_for_vision(reloaded_pm, monkeypatch, tmp_path):
    """Vision models get mlx_vlm's --max-kv-size, never --max-kv-cache-size."""
    exe = tmp_path / "mlx_vlm.server"
    exe.write_text("#!/bin/sh\n")
    monkeypatch.setattr(reloaded_pm, "_MLX_VLM_SERVER", exe)

    cfg = reloaded_pm.config.ModelConfig(
        name="vision-model", type="vision", hf_path="/models/vision", max_kv_cache_size=4096
    )
    cmd = reloaded_pm._build_command(cfg)

    assert cmd[cmd.index("--max-kv-size") + 1] == "4096"
    assert "--max-kv-cache-size" not in cmd


def test_build_command_ignores_kv_cap_for_text(reloaded_pm, monkeypatch, tmp_path, caplog):
    """mlx_lm.server has no token-based KV cap, so the flag must be omitted."""
    import logging

    caplog.set_level(logging.WARNING)
    exe = tmp_path / "mlx_lm.server"
    exe.write_text("#!/bin/sh\n")
    monkeypatch.setattr(reloaded_pm, "_MLX_LM_SERVER", exe)

    cfg = reloaded_pm.config.ModelConfig(
        name="text-model", type="text", hf_path="/models/text", max_kv_cache_size=4096
    )
    cmd = reloaded_pm._build_command(cfg)

    assert "--max-kv-size" not in cmd
    assert "--max-kv-cache-size" not in cmd
    assert "max_kv_cache_size is ignored" in caplog.text


# ---------------------------------------------------------------------------
# Readiness gate — /health 200 is not enough while mlx_vlm is preloading
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (200, {"status": "ok"}, "ready"),  # mlx_lm / older mlx_vlm: no readiness fields
        (200, {"model_ready": True, "preload_in_progress": False}, "ready"),
        (200, {"model_ready": False, "preload_in_progress": True}, "loading"),
        (200, {"model_ready": False, "preload_in_progress": False}, "loading"),
        (
            200,
            {
                "model_ready": False,
                "preload_in_progress": False,
                "preload_failures": {"default": {"error": "boom"}},
            },
            "failed",
        ),
        (503, {"model_ready": True}, "loading"),
    ],
)
def test_health_status(reloaded_pm, status, body, expected):
    import httpx

    assert reloaded_pm._health_status(httpx.Response(status, json=body)) == expected


def test_health_status_non_json_200_is_ready(reloaded_pm):
    import httpx

    assert reloaded_pm._health_status(httpx.Response(200, text="OK")) == "ready"


# ---------------------------------------------------------------------------
# Worker exit after READY — reap instead of serving 500 forever
# ---------------------------------------------------------------------------


class _ExitedProc:
    """A Popen stand-in for a worker that has already exited."""

    pid = 4242

    def __init__(self, code=-9):
        self.returncode = code

    def poll(self):
        return self.returncode


def _make_ready(pm, model="test-text-model", proc=None):
    pm._active_model = model
    pm._state = pm.ModelState.READY
    pm._process = proc or _ExitedProc()


def test_get_status_reaps_exited_worker(reloaded_pm):
    _make_ready(reloaded_pm)
    status = reloaded_pm.get_status()
    assert status["state"] == "idle"
    assert status["pid"] is None
    assert status["active_model"] is None


def test_reap_leaves_live_worker_alone(reloaded_pm):
    class Live:
        pid = 1

        def poll(self):
            return None

    _make_ready(reloaded_pm, proc=Live())
    assert reloaded_pm._reap_exited_worker() is False
    assert reloaded_pm._state == reloaded_pm.ModelState.READY


@pytest.mark.asyncio
async def test_ensure_model_reloads_after_worker_exit(reloaded_pm, monkeypatch):
    """A worker that died after READY must be reloaded on the next request, not proxied to."""
    _make_ready(reloaded_pm)
    switched = []

    async def fake_switch(model_name):
        switched.append(model_name)
        reloaded_pm._active_model = model_name
        reloaded_pm._state = reloaded_pm.ModelState.READY
        reloaded_pm._process = None

    monkeypatch.setattr(reloaded_pm, "_switch_model", fake_switch)
    cold = await reloaded_pm.ensure_model("test-text-model")
    assert switched == ["test-text-model"]
    assert cold is True
    # No failure cooldown: the crash is not a load failure.
    assert reloaded_pm._failure_cooldown_remaining("test-text-model") == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("model_type", ["vision", "text"])
async def test_failed_preload_ends_the_worker_and_reports_the_failure(
    reloaded_pm, monkeypatch, model_type
):
    """A server that stays up after a failed preload is stopped, never READY nor waited out."""
    from types import SimpleNamespace

    import httpx

    rpm = reloaded_pm
    worker = SimpleNamespace(pid=7, returncode=None)
    worker.poll = lambda: worker.returncode
    worker.terminate = lambda: setattr(worker, "returncode", -15)

    def respond(_request):
        return httpx.Response(
            200, json={"model_ready": False, "preload_failures": {"text_generation": "x"}}
        )

    real = httpx.AsyncClient
    monkeypatch.setattr(
        rpm.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(respond))
    )

    async def no_wait(_seconds):
        return None

    monkeypatch.setattr(rpm.asyncio, "sleep", no_wait)
    name = "test-text-model"
    rpm.config.MODELS[name].type = model_type
    rpm._process, rpm._active_model, rpm._attempt = worker, name, None
    rpm._state = rpm.ModelState.LOADING
    await rpm._health_check_loop(worker)
    assert worker.returncode == -15
    assert rpm._state == rpm.ModelState.FAILED
