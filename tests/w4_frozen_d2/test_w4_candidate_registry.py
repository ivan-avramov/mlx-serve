"""M86 W4 delivery 2 (mlx-serve): the candidate's registry interface (``ModelConfig.tq4_exact_verify_below``: None = absent, a positive
int otherwise; flag ``--tq4-exact-verify-below``) and the designer's clarifications 4 and 7 (``max_kv_cache_size`` unset: T accepted;
the key on a non-vision entry without ``tq4_attention: m72_v1`` refused). Baseline: ``ModelConfig`` has no such field, so every test
here fails on the baseline with TypeError / a missing flag. Classes: [new] new behaviour, [invariant] today's argv unchanged.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from mlx_serve import process_manager as pm
from mlx_serve.config import ModelConfig

FULL = dict(
    name="configured", type="vision", hf_path="org/model", kv_bits=4, kv_quant_scheme="turboquant",
    attention_policy="fused_v1", mtp_verify_scan="joint_v1", draft_kind="mtp", tq4_attention="m72_v1",
    max_kv_cache_size=262144,
)  # fmt: skip


def make(**over):
    return ModelConfig(**{**FULL, **over})


def load_yaml(tmp_path, monkeypatch, line):
    from mlx_serve import config

    path = tmp_path / "d2.yaml"
    path.write_text(
        "models:\n  - name: configured\n    type: vision\n    hf_path: local-model\n    kv_bits: 4\n"
        "    kv_quant_scheme: turboquant\n    attention_policy: fused_v1\n    mtp_verify_scan: joint_v1\n"
        "    draft_kind: mtp\n    tq4_attention: m72_v1\n    max_kv_cache_size: 262144\n" + line
    )
    monkeypatch.setattr(config, "_CONFIG_PATH", path)
    return config._load()[0]["configured"]


# [new] absent is None and passes no flag; the value is an int
def test_absent_is_none_and_value_is_int():
    assert make().tq4_exact_verify_below is None
    assert make(tq4_exact_verify_below=65536).tq4_exact_verify_below == 65536


# [new] clarification 4: no cap (max_kv_cache_size 0) -> no bound, T accepted
def test_t_accepted_without_a_cap():
    assert (
        make(max_kv_cache_size=0, tq4_exact_verify_below=1_000_000).tq4_exact_verify_below
        == 1_000_000
    )


# [new] clarification 7: not vision / not m72_v1 refused (type text, tq4_attention absent, m72_exact)
@pytest.mark.parametrize(
    "over", [dict(type="text"), dict(tq4_attention=""), dict(tq4_attention="m72_exact")]
)
def test_refused_off_the_v_entry(over):
    assert make(tq4_exact_verify_below=65536)
    with pytest.raises(ValueError):
        make(**over, tq4_exact_verify_below=65536)


# [new] 0, negatives, bool, float, string refused by the dataclass; the registry refuses YAML null (read as present, not absent)
@pytest.mark.parametrize("value", [0, -1, True, False, 1.5, 65536.0, "65536", "abc", [65536]])
def test_dataclass_refuses_non_positive_ints(value):
    with pytest.raises(ValueError, match="tq4_exact_verify_below"):
        make(tq4_exact_verify_below=value)


@pytest.mark.parametrize(
    "line", ["null", "~", "''", "'65536'", "true", "65536.0", "0", "-3", "262144", "300000"]
)
def test_registry_refuses(tmp_path, monkeypatch, line):
    ok = load_yaml(tmp_path, monkeypatch, "    tq4_exact_verify_below: 65536\n")
    assert ok.tq4_exact_verify_below == 65536
    with pytest.raises(ValueError, match="tq4_exact_verify_below"):
        load_yaml(tmp_path, monkeypatch, f"    tq4_exact_verify_below: {line}\n")


# [new] registry -> worker argv: once, decimal, only with the key; None (explicit) = nothing emitted; nothing else changes
def test_argv(monkeypatch, tmp_path):
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))
    bare = pm._build_command(make())
    assert "--tq4-exact-verify-below" not in bare
    assert pm._build_command(make(tq4_exact_verify_below=None)) == bare
    cmd = pm._build_command(make(tq4_exact_verify_below=65536))
    assert (
        cmd.count("--tq4-exact-verify-below") == 1
        and cmd[cmd.index("--tq4-exact-verify-below") + 1] == "65536"
    )
    i = cmd.index("--tq4-exact-verify-below")
    assert cmd[:i] + cmd[i + 2 :] == bare
    loaded = load_yaml(tmp_path, monkeypatch, "    tq4_exact_verify_below: 65536\n")
    assert pm._build_command(loaded).count("--tq4-exact-verify-below") == 1
