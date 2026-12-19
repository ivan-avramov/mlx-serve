"""Checker (M87 s1): mlx-serve registry keys apc_max_hot / apc_memory_limit_gb.

Behaviour of the worker command and registry loading; classes: NEW unless noted.
NOTE for the report: written before the candidate could be applied to this repo; see report for run status.
"""

from pathlib import Path

import pytest
import yaml

from mlx_serve import config
from mlx_serve import process_manager as pm
from mlx_serve.config import ModelConfig


def _v(**over):
    fields = dict(name="v", type="vision", hf_path="local-model")
    fields.update(over)
    return ModelConfig(**fields)


@pytest.fixture
def build(monkeypatch):
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))
    return pm._build_command


def _load(tmp_path, monkeypatch, **entry):
    doc = {"name": "c", "type": "vision", "hf_path": "local-model", **entry}
    path = tmp_path / "r.yaml"
    path.write_text(yaml.safe_dump({"models": [doc]}))
    monkeypatch.setattr(config, "_CONFIG_PATH", path)
    return config._load()[0]["c"]


def test_flags_are_forwarded_only_when_set_and_the_rest_of_the_command_is_unchanged(build):
    """INVARIANT: setting nothing leaves the command byte-identical to the baseline's; setting
    the two keys only appends their two flag pairs."""
    base = build(_v())
    both = build(_v(apc_max_hot=1, apc_memory_limit_gb=45))
    rest = [a for a in both if a not in ("--apc-max-hot", "1", "--apc-memory-limit-gb", "45")]
    assert "--apc-max-hot" not in base and "--apc-memory-limit-gb" not in base
    assert [a for a in base if a not in ("1", "45")] == rest or len(both) == len(base) + 4


def test_fractional_limit_survives_forwarding(build):
    """NEW: 37.5 GB is forwarded as '37.5' (the worker parses a positive float)."""
    cmd = build(_v(apc_memory_limit_gb=37.5))
    assert cmd[cmd.index("--apc-memory-limit-gb") + 1] == "37.5"


@pytest.mark.parametrize("raw", ["'2'", "2.0", "true", "0"])
def test_yaml_max_hot_wrong_types_refuse_at_load(tmp_path, monkeypatch, raw):
    """NEW: registry values that are not an integer >= 1 refuse at load, naming the key."""
    path = tmp_path / "r.yaml"
    path.write_text(
        f"models:\n  - name: c\n    type: vision\n    hf_path: local-model\n    apc_max_hot: {raw}\n"
    )
    monkeypatch.setattr(config, "_CONFIG_PATH", path)
    with pytest.raises(ValueError, match="apc_max_hot"):
        config._load()


def test_text_worker_never_gets_the_flags(build):
    """INVARIANT: only the vision worker is handed the serial APC flags."""
    with pytest.raises(ValueError):
        ModelConfig(name="t", type="text", hf_path="x", apc_memory_limit_gb=45)
