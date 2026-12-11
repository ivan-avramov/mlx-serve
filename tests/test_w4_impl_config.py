"""M86 W4: registry key `tq4_exact_verify_below` on the m72_v1 entry — parsing, every refusal of the
specification's Design 2 at the registry, and forwarding registry key -> worker argv."""

from pathlib import Path

import pytest
import yaml

from mlx_serve import config
from mlx_serve import process_manager as pm
from mlx_serve.config import ModelConfig

FLAG = "--tq4-exact-verify-below"


def _v(**over):
    """The shipped V entry (TQ4 KV + MTP + both native16 policies + m72_v1) with a 256K cap."""
    fields = dict(
        name="v",
        type="vision",
        hf_path="local-model",
        kv_bits=4,
        kv_quant_scheme="turboquant",
        draft_kind="mtp",
        attention_policy="fused_v1",
        mtp_verify_scan="joint_v1",
        tq4_attention="m72_v1",
        max_kv_cache_size=262144,
    )
    fields.update(over)
    return ModelConfig(**fields)


V_YAML = dict(
    kv_bits=4,
    kv_quant_scheme="turboquant",
    draft_kind="mtp",
    attention_policy="fused_v1",
    mtp_verify_scan="joint_v1",
    tq4_attention="m72_v1",
    max_kv_cache_size=262144,
)


def _load(tmp_path, monkeypatch, **entry):
    doc = {"name": "configured", "type": "vision", "hf_path": "local-model", **entry}
    path = tmp_path / "w4.yaml"
    path.write_text(yaml.safe_dump({"models": [doc]}))
    monkeypatch.setattr(config, "_CONFIG_PATH", path)
    return config._load()[0]["configured"]


@pytest.fixture
def build(monkeypatch):
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))
    return pm._build_command


# ------------------------------------------------------------------ accepted values
@pytest.mark.parametrize("t", [1, 2048, 65536, 262143])
def test_valid_threshold_accepted(t):
    assert _v(tq4_exact_verify_below=t).tq4_exact_verify_below == t


def test_absent_is_none_by_default():
    assert _v().tq4_exact_verify_below is None
    assert ModelConfig(name="m", type="vision", hf_path="x").tq4_exact_verify_below is None


def test_no_cap_accepts_any_positive_threshold():
    # max_kv_cache_size 0 = no cap declared: there is nothing to compare T against
    assert _v(max_kv_cache_size=0, tq4_exact_verify_below=10**9).tq4_exact_verify_below == 10**9


def test_yaml_key_loads(tmp_path, monkeypatch):
    cfg = _load(tmp_path, monkeypatch, tq4_exact_verify_below=65536, **V_YAML)
    assert cfg.tq4_exact_verify_below == 65536


def test_yaml_key_absent(tmp_path, monkeypatch):
    assert _load(tmp_path, monkeypatch, **V_YAML).tq4_exact_verify_below is None


# ------------------------------------------------------------------ refusals: the value
@pytest.mark.parametrize(
    "value",
    [True, False, 65536.0, 1.5, "65536", "off", "", 0, -1, -65536, [65536], {}],
    ids=repr,
)
def test_invalid_value_refused(value):
    with pytest.raises(ValueError, match="tq4_exact_verify_below.*positive integer"):
        _v(tq4_exact_verify_below=value)


@pytest.mark.parametrize(
    "value", [True, False, 65536.0, "65536", "", 0, -1, None, [65536]], ids=repr
)
def test_yaml_invalid_value_refused(tmp_path, monkeypatch, value):
    # an explicit key is never read as absent (YAML null included)
    with pytest.raises(ValueError, match="tq4_exact_verify_below"):
        _load(tmp_path, monkeypatch, tq4_exact_verify_below=value, **V_YAML)


# ------------------------------------------------------------------ refusals: the combination
def test_refused_with_m72_exact():
    with pytest.raises(ValueError, match="tq4_exact_verify_below.*requires tq4_attention 'm72_v1'"):
        _v(tq4_attention="m72_exact", tq4_exact_verify_below=65536)


def test_refused_with_tq4_attention_absent():
    with pytest.raises(ValueError, match="requires tq4_attention 'm72_v1' \\(got absent\\)"):
        ModelConfig(name="m", type="vision", hf_path="x", tq4_exact_verify_below=65536)


def test_refused_with_tq4_attention_absent_on_a_native_mtp_entry():
    with pytest.raises(ValueError, match="requires tq4_attention 'm72_v1'"):
        ModelConfig(
            name="m",
            type="vision",
            hf_path="x",
            draft_kind="mtp",
            attention_policy="fused_v1",
            mtp_verify_scan="joint_v1",
            tq4_exact_verify_below=65536,
        )


def test_refused_with_mtp_off():
    # m72_v1 with no drafter is a valid entry (M77); the gate on it is not
    assert _v(draft_kind="", mtp_verify_scan="").tq4_attention == "m72_v1"
    with pytest.raises(ValueError, match="tq4_exact_verify_below.*requires MTP ON"):
        _v(draft_kind="", mtp_verify_scan="", tq4_exact_verify_below=65536)


def test_refused_with_mtp_verify_ab():
    assert _v(mtp_verify_ab=True).mtp_verify_ab is True
    with pytest.raises(ValueError, match="tq4_exact_verify_below.*mtp_verify_ab"):
        _v(mtp_verify_ab=True, tq4_exact_verify_below=65536)


@pytest.mark.parametrize("t", [262144, 262145, 10**7])
def test_refused_at_or_above_max_kv_cache_size(t):
    with pytest.raises(ValueError, match="must be below max_kv_cache_size \\(262144\\)"):
        _v(tq4_exact_verify_below=t)


@pytest.mark.parametrize(
    "over",
    [
        {"tq4_attention": "m72_exact"},
        {"draft_kind": "", "mtp_verify_scan": ""},
        {"mtp_verify_ab": True},
        {"max_kv_cache_size": 65536},
    ],
    ids=["m72_exact", "mtp_off", "mtp_verify_ab", "at_cap"],
)
def test_yaml_combination_refused(tmp_path, monkeypatch, over):
    entry = {**V_YAML, **over}
    with pytest.raises(ValueError, match="tq4_exact_verify_below"):
        _load(tmp_path, monkeypatch, tq4_exact_verify_below=65536, **entry)


def test_yaml_refused_with_tq4_attention_absent(tmp_path, monkeypatch):
    entry = {k: v for k, v in V_YAML.items() if k not in ("tq4_attention", "kv_bits")}
    with pytest.raises(ValueError, match="tq4_exact_verify_below"):
        _load(tmp_path, monkeypatch, tq4_exact_verify_below=65536, **entry)


# ------------------------------------------------------------------ forwarding: registry key -> worker argv
def test_registry_key_reaches_the_worker_argv(tmp_path, monkeypatch, build):
    cfg = _load(tmp_path, monkeypatch, tq4_exact_verify_below=65536, **V_YAML)
    cmd = build(cfg)
    assert cmd.count(FLAG) == 1
    assert cmd[cmd.index(FLAG) + 1] == "65536"
    assert cmd[cmd.index("--tq4-attention") + 1] == "m72_v1"
    assert cmd[cmd.index("--max-kv-size") + 1] == "262144"


def test_absent_key_leaves_the_argv_unchanged(tmp_path, monkeypatch, build):
    absent = build(_load(tmp_path, monkeypatch, **V_YAML))
    assert FLAG not in absent
    gated = build(_load(tmp_path, monkeypatch, tq4_exact_verify_below=65536, **V_YAML))
    i = gated.index(FLAG)
    assert gated[:i] + gated[i + 2 :] == absent
