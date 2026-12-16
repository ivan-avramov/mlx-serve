"""M87 stage 1: registry keys `apc_max_hot` / `apc_memory_limit_gb` — parsing, refusals, and
forwarding registry key -> worker argv only when set."""

from pathlib import Path

import pytest
import yaml

from mlx_serve import config
from mlx_serve import process_manager as pm
from mlx_serve.config import ModelConfig

HOT, LIMIT = "--apc-max-hot", "--apc-memory-limit-gb"


def _v(**over):
    fields = dict(name="v", type="vision", hf_path="local-model")
    fields.update(over)
    return ModelConfig(**fields)


def _load(tmp_path, monkeypatch, **entry):
    doc = {"name": "configured", "type": "vision", "hf_path": "local-model", **entry}
    path = tmp_path / "m87.yaml"
    path.write_text(yaml.safe_dump({"models": [doc]}))
    monkeypatch.setattr(config, "_CONFIG_PATH", path)
    return config._load()[0]["configured"]


@pytest.fixture
def build(monkeypatch):
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))
    return pm._build_command


def test_absent_by_default_and_not_forwarded(build):
    cfg = _v()
    assert cfg.apc_max_hot is None and cfg.apc_memory_limit_gb is None
    cmd = build(cfg)
    assert HOT not in cmd and LIMIT not in cmd


def test_set_keys_are_forwarded_as_worker_flags(build):
    cmd = build(_v(apc_max_hot=1, apc_memory_limit_gb=45))
    assert cmd[cmd.index(HOT) + 1] == "1"
    assert cmd[cmd.index(LIMIT) + 1] == "45"
    cmd = build(_v(apc_memory_limit_gb=45.5))
    assert HOT not in cmd and cmd[cmd.index(LIMIT) + 1] == "45.5"


def test_yaml_keys_load(tmp_path, monkeypatch):
    cfg = _load(tmp_path, monkeypatch, apc_max_hot=3, apc_memory_limit_gb=45)
    assert (cfg.apc_max_hot, cfg.apc_memory_limit_gb) == (3, 45)
    cfg = _load(tmp_path, monkeypatch)
    assert (cfg.apc_max_hot, cfg.apc_memory_limit_gb) == (None, None)


@pytest.mark.parametrize("value", [0, -1, 1.5, "2", True])
def test_bad_max_hot_refused(value):
    with pytest.raises(ValueError, match="apc_max_hot"):
        _v(apc_max_hot=value)


@pytest.mark.parametrize("value", [0, -2.0, float("nan"), float("inf"), "45", True])
def test_bad_memory_limit_refused(value):
    with pytest.raises(ValueError, match="apc_memory_limit_gb"):
        _v(apc_memory_limit_gb=value)


@pytest.mark.parametrize("key", ["apc_max_hot", "apc_memory_limit_gb"])
def test_explicit_null_refused(tmp_path, monkeypatch, key):
    with pytest.raises(ValueError, match=f"{key} null"):
        _load(tmp_path, monkeypatch, **{key: None})


def test_keys_require_a_vision_worker():
    with pytest.raises(ValueError, match="type 'vision'"):
        ModelConfig(name="t", type="text", hf_path="x", apc_max_hot=2)
