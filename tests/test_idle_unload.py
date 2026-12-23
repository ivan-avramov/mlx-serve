"""The idle watcher unloads an idle worker only: never one that is answering, never with keep_alive -1."""

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from mlx_serve import inline_manager, router
from mlx_serve import process_manager as pm

MODEL = "m"


class Worker:
    pid = 7
    returncode = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = -15

    kill = terminate

    def wait(self):
        return self.returncode


@pytest.fixture
def ready(monkeypatch):
    """A READY worker whose last request started ten minutes ago, with a one minute timeout."""
    worker = Worker()
    cfg = SimpleNamespace(name=MODEL, type="vision", hf_path="org/m", extra_body={})
    monkeypatch.setattr(pm.config, "MODELS", {MODEL: cfg})
    monkeypatch.setattr(pm.config, "INACTIVITY_TIMEOUT", 60)
    for name, value in {
        "_process": worker,
        "_active_model": MODEL,
        "_state": pm.ModelState.READY,
        "_attempt": None,
        "_inactivity_timeout": 60,
        "_last_request_at": datetime.now(UTC) - timedelta(minutes=10),
        "_switch_lock": asyncio.Lock(),
        "_stderr_log_handle": None,
        "_requests_in_flight": set(),
    }.items():
        monkeypatch.setattr(pm, name, value, raising=False)
    return worker


async def tick(monkeypatch, module=pm):
    """Run exactly one pass of the module's watcher."""

    class Done(Exception):
        pass

    passes = iter([None])

    async def sleep(_seconds):
        if next(passes, Done) is Done:
            raise Done

    with monkeypatch.context() as m:
        m.setattr(module.asyncio, "sleep", sleep)
        with pytest.raises(Done):
            await module.start_inactivity_watcher()


def expire():
    pm._last_request_at = datetime.now(UTC) - timedelta(minutes=10)


async def test_idle_worker_is_unloaded(ready, monkeypatch):
    await tick(monkeypatch)
    assert ready.returncode == -15
    assert pm._state == pm.ModelState.IDLE


async def test_negative_keep_alive_never_unloads(ready, monkeypatch):
    pm.set_keep_alive(router._parse_keep_alive("-1"))
    await tick(monkeypatch)
    assert ready.returncode is None


async def test_negative_keep_alive_never_unloads_an_inline_model(monkeypatch):
    unloaded = []

    async def unload():
        unloaded.append(True)

    monkeypatch.setattr(inline_manager, "unload", unload)
    monkeypatch.setattr(inline_manager, "_state", inline_manager.InlineModelState.READY)
    monkeypatch.setattr(
        inline_manager, "_last_request_at", datetime.now(UTC) - timedelta(minutes=10)
    )
    monkeypatch.setattr(inline_manager, "_inactivity_timeout", -1)
    await tick(monkeypatch, inline_manager)
    assert not unloaded
    monkeypatch.setattr(inline_manager, "_inactivity_timeout", 60)
    await tick(monkeypatch, inline_manager)
    assert unloaded


@pytest.fixture
def served(ready, monkeypatch):
    """The real router in front of a fake worker that waits for `release` before it answers."""
    gate = SimpleNamespace(started=asyncio.Event(), release=asyncio.Event(), fail=False)

    gate.closed = 0

    class Body(httpx.AsyncByteStream):
        async def aclose(self):
            gate.closed += 1

        async def __aiter__(self):
            yield b'data: {"choices": [{"delta": {"content": "a"}}]}\n\n'
            gate.started.set()
            await gate.release.wait()
            yield b"data: [DONE]\n\n"

    async def handler(request):
        if b'"stream":true' in request.content.replace(b" ", b""):
            return httpx.Response(200, stream=Body())
        gate.started.set()
        await gate.release.wait()
        if gate.fail:
            raise httpx.ReadError("worker gone")
        return httpx.Response(200, json={"usage": {}})

    monkeypatch.setattr(
        router, "_HTTP_CLIENT", httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    app = FastAPI()
    app.include_router(router.router, prefix="/v1")
    gate.app = app
    gate.client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://t"
    )
    gate.path = "/v1/chat/completions"
    return gate


@pytest.mark.parametrize("stream", [True, False])
async def test_a_running_request_keeps_its_worker(ready, served, monkeypatch, stream):
    task = asyncio.create_task(
        served.client.post(served.path, json={"model": MODEL, "stream": stream})
    )
    await asyncio.wait_for(served.started.wait(), 5)
    expire()  # the request has been running longer than the timeout
    await tick(monkeypatch)
    assert ready.returncode is None
    assert pm.get_status()["unload_at"] is None
    served.release.set()
    assert (await asyncio.wait_for(task, 5)).status_code == 200
    # Idle time counts from the end of the request.
    await tick(monkeypatch)
    assert ready.returncode is None
    expire()
    await tick(monkeypatch)
    assert ready.returncode == -15


async def test_a_failed_request_releases_its_worker(ready, served, monkeypatch):
    served.fail = True
    served.release.set()
    response = await served.client.post(served.path, json={"model": MODEL})
    assert response.status_code == 500
    expire()
    await tick(monkeypatch)
    assert ready.returncode == -15


@pytest.mark.parametrize("sends", [0, 1])
async def test_a_disconnected_stream_releases_its_worker(ready, served, monkeypatch, sends):
    """The client leaves before the response starts, or after its headers."""
    import json

    body = json.dumps({"model": MODEL, "stream": True}).encode()
    inbox = iter([{"type": "http.request", "body": body, "more_body": False}])
    count = 0

    async def receive():
        message = next(inbox, None)
        return message or {"type": "http.disconnect"}

    async def send(_message):
        nonlocal count
        if count >= sends:
            raise OSError("client gone")
        count += 1

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": served.path,
        "raw_path": served.path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 2),
    }
    call = asyncio.create_task(served.app(scope, receive, send))
    done, _ = await asyncio.wait({call}, timeout=5)
    assert done, "the disconnect did not end the response"
    assert call.exception() is not None
    assert served.closed == 1  # the worker is told to stop generating
    expire()
    await tick(monkeypatch)
    assert ready.returncode == -15


async def test_a_replaced_worker_does_not_inherit_running_requests(ready, monkeypatch):
    end = pm.begin_request()
    await pm._terminate_current()
    pm._process, pm._active_model, pm._state = Worker(), MODEL, pm.ModelState.READY
    end_second = pm.begin_request()
    expire()
    before, second = pm._last_request_at, pm._process
    end()  # the old request ends late: it changes nothing for the new worker
    assert pm._last_request_at == before
    await tick(monkeypatch)
    assert second.returncode is None
    end_second()
    expire()
    await tick(monkeypatch)
    assert second.returncode == -15


async def test_a_worker_is_not_idle_when_it_becomes_ready(ready, monkeypatch):
    """The request that caused the load has not resumed yet when the watcher looks."""
    pm._state = pm.ModelState.LOADING
    monkeypatch.setattr(pm, "_readiness_timeout", lambda _cfg: 60)
    monkeypatch.setattr(pm, "_loading_started_at", 1.0)
    real = httpx.AsyncClient
    transport = httpx.MockTransport(lambda _r: httpx.Response(200, json={"model_ready": True}))
    monkeypatch.setattr(pm.httpx, "AsyncClient", lambda **_kw: real(transport=transport))
    await pm._health_check_loop(ready)
    assert pm._state == pm.ModelState.READY
    await tick(monkeypatch)
    assert ready.returncode is None


@pytest.mark.parametrize("route", ["load", "chat"])
async def test_keep_alive_survives_a_cold_load(ready, served, monkeypatch, route):
    async def cold_load(_model):
        await pm._terminate_current()  # a load resets the timeout to the configured one
        pm._process, pm._active_model, pm._state = Worker(), MODEL, pm.ModelState.READY
        return True

    monkeypatch.setattr(pm, "ensure_model", cold_load)
    served.release.set()
    path = served.path if route == "chat" else "/v1/models/load"
    response = await served.client.post(path, json={"model": MODEL, "keep_alive": "240m"})
    assert response.status_code == 200
    assert pm._inactivity_timeout == 240 * 60


async def test_a_worker_that_misses_its_deadline_is_stopped(ready, monkeypatch):
    pm._state = pm.ModelState.LOADING
    monkeypatch.setattr(pm, "_readiness_timeout", lambda _cfg: 0)
    monkeypatch.setattr(pm, "_diagnose_failure", lambda **_k: {"reason": "timeout"})
    monkeypatch.setattr(pm, "_record_failure", lambda *_a: None)
    await pm._health_check_loop(ready)
    assert pm._state == pm.ModelState.FAILED
    assert ready.returncode == -15
