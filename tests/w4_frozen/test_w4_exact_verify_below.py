"""M86 W4 (frozen, delivery 1): registry key ``tq4_exact_verify_below`` in mlx-serve: parsing, the refusals of spec Design 2 at the
registry, and the pass-through to the worker command line (spec ``.w4-material/spec.md`` v0.2, Design 2, Acceptance I4/I5, "Forwarding
is proven by an mlx-serve unit test (registry key -> worker argv)").

THE ONLY NAME TO ADJUST: ``WORKER_FLAG`` below (the worker flag is the implementer's). ``test_the_flag_is_discovered_from_the_argv``
finds the flag from the argv itself (the one new option whose value is T), so a rename shows there first and the other argv tests
read the discovered flag rather than the constant.

Every test is classed in its comment: [new] exercises new behaviour, [invariant] preserves an invariant of today's code,
[fix] reproduces a failure / refusal the specification changes.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from mlx_serve import process_manager as pm
from mlx_serve.config import ModelConfig

KEY = "tq4_exact_verify_below"
WORKER_FLAG = "--tq4-exact-verify-below"
T = 65536
FULL = dict(
    name="configured",
    type="vision",
    hf_path="org/model",
    kv_bits=4,
    kv_quant_scheme="turboquant",
    attention_policy="fused_v1",
    mtp_verify_scan="joint_v1",
    draft_kind="mtp",
    tq4_attention="m72_v1",
    max_kv_cache_size=262144,
)
YAML_FULL = {k: v for k, v in FULL.items() if k not in ("name", "type", "hf_path")}


def make(**over):
    return ModelConfig(**{**FULL, **over})


def load(tmp_path, monkeypatch, **entry):
    from mlx_serve import config

    doc = {"models": [{"name": "configured", "type": "vision", "hf_path": "local-model", **entry}]}
    path = tmp_path / "w4.yaml"
    path.write_text(yaml.safe_dump(doc))
    monkeypatch.setattr(config, "_CONFIG_PATH", path)
    return config._load()[0]["configured"]


def load_raw(tmp_path, monkeypatch, text):
    """The registry loaded from literal YAML text (so YAML-native bool / float / string spellings are what the loader sees)."""
    from mlx_serve import config

    path = tmp_path / "w4raw.yaml"
    path.write_text(text)
    monkeypatch.setattr(config, "_CONFIG_PATH", path)
    return config._load()[0]["configured"]


def raw_entry(value_yaml, extra=""):
    return (
        "models:\n  - name: configured\n    type: vision\n    hf_path: local-model\n"
        "    kv_bits: 4\n    kv_quant_scheme: turboquant\n    attention_policy: fused_v1\n"
        "    mtp_verify_scan: joint_v1\n    draft_kind: mtp\n    tq4_attention: m72_v1\n"
        f"    max_kv_cache_size: 262144\n    {KEY}: {value_yaml}\n{extra}"
    )


# ================================================================== parsing
# [invariant] the key is optional: absent reads as a falsy default (no runtime default, spec Design 2)
def test_key_defaults_to_absent(tmp_path, monkeypatch):
    model = load(tmp_path, monkeypatch, **YAML_FULL)
    assert not getattr(model, KEY, None)


# [new] the adoption value loads, as an int, with its companions
def test_adoption_value_loads_from_the_registry(tmp_path, monkeypatch):
    model = load(tmp_path, monkeypatch, **YAML_FULL, **{KEY: T})
    assert getattr(model, KEY) == T and type(getattr(model, KEY)) is int
    assert model.tq4_attention == "m72_v1"


# [new] the complete combination is accepted directly, with 1 (the smallest positive) and one below the cache capacity
@pytest.mark.parametrize("value", (1, 2048, T, 262143))
def test_valid_values_are_accepted(value):
    assert getattr(make(**{KEY: value}), KEY) == value


# [invariant] with the key absent nothing about today's entries changes: the shipped V and X entries stay valid
@pytest.mark.parametrize("mode", ("m72_v1", "m72_exact"))
def test_entries_without_the_key_stay_valid(mode):
    assert not getattr(make(tq4_attention=mode), KEY, None)


# ================================================================== refusals at the registry (spec Design 2)
# [new] a non-int is refused as a value in the registry file: bool / float / string / null, in YAML's own spellings
@pytest.mark.parametrize(
    "value_yaml",
    [
        "true",
        "false",
        "65536.0",
        "1.5",
        "1e5",
        "'65536'",
        "abc",
        "'true'",
        "null",
        "''",
        "[65536]",
        "0",
        "-1",
        "-65536",
    ],
)
def test_registry_refuses_malformed_values(tmp_path, monkeypatch, value_yaml):
    assert (
        getattr(load_raw(tmp_path, monkeypatch, raw_entry("65536")), KEY) == T
    )  # control: the key is known and valid
    with pytest.raises(ValueError, match=KEY):
        load_raw(tmp_path, monkeypatch, raw_entry(value_yaml))


# [new] the same refusals on the dataclass (programmatic construction), the error names the key
@pytest.mark.parametrize("value", [True, False, 65536.0, 1.5, "65536", "abc", 0, -1, -65536, [T]])
def test_config_refuses_malformed_values(value):
    # amended (delivery 3): ``None`` is the dataclass default and means absent (not refused here); YAML ``null`` stays refused, at
    # the registry (``test_registry_refuses_malformed_values`` has ``null``)
    assert getattr(make(**{KEY: T}), KEY) == T  # control
    with pytest.raises(ValueError, match=KEY):
        make(**{KEY: value})


# [new] the dataclass default None is absent: accepted, with any companions (no key to validate)
def test_config_none_is_absent():
    assert make(**{KEY: None}).tq4_exact_verify_below is None
    assert make(**{KEY: None}, tq4_attention="m72_exact").tq4_exact_verify_below is None


# [new] with m72_exact (X has nothing to gate)
def test_refused_with_m72_exact():
    assert getattr(make(**{KEY: T}), KEY) == T
    with pytest.raises(ValueError, match=KEY):
        make(tq4_attention="m72_exact", **{KEY: T})


# [new] with tq4_attention absent (the key is meaningless without V): kv_bits 0 native shipped combination and the TQ4 shape alike
@pytest.mark.parametrize(
    "over", [dict(tq4_attention="", kv_bits=0), dict(tq4_attention="")], ids=["native", "tq4-shape"]
)
def test_refused_with_tq4_attention_absent(over):
    assert getattr(make(**{KEY: T}), KEY) == T
    with pytest.raises(ValueError):
        make(**over, **{KEY: T})


# [new] with MTP off (no drafter), including the legal MTP-off V entry shape (M77: no joint scan, per_query)
@pytest.mark.parametrize(
    "over",
    [dict(draft_kind="", mtp_verify_scan="per_query"), dict(draft_kind="", mtp_verify_scan="")],
    ids=["per_query", "scan-absent"],
)
def test_refused_with_mtp_off(over):
    assert getattr(make(**{KEY: T}), KEY) == T
    assert make(**over).draft_kind == ""  # the MTP-off V entry itself is valid without the key
    with pytest.raises(ValueError, match=KEY):
        make(**over, **{KEY: T})


# [new] with the A/B instrument
def test_refused_with_mtp_verify_ab():
    assert getattr(make(**{KEY: T}), KEY) == T
    with pytest.raises(ValueError):
        make(mtp_verify_ab=True, **{KEY: T})


# [new] T >= the entry's max_kv_cache_size: the gate could never open (equal and above refused; one below accepted)
@pytest.mark.parametrize("value", (262144, 262145, 1_000_000))
def test_refused_when_not_below_max_kv_cache_size(value):
    assert getattr(make(**{KEY: 262143}), KEY) == 262143
    with pytest.raises(ValueError, match=KEY):
        make(**{KEY: value})


# [new] the same at the registry file
def test_registry_refuses_t_at_max_kv_cache_size(tmp_path, monkeypatch):
    assert getattr(load_raw(tmp_path, monkeypatch, raw_entry("262143")), KEY) == 262143  # control
    with pytest.raises(ValueError, match=KEY):
        load_raw(tmp_path, monkeypatch, raw_entry("262144"))


# [new] the key on a non-vision entry is refused (only the vision worker has the mode)
def test_refused_on_a_non_vision_entry():
    with pytest.raises(ValueError):
        ModelConfig(name="t", type="text", hf_path="x", **{KEY: T})


# [invariant] today's rules for the companions still apply with the key set
def test_companion_rules_still_apply_with_the_key():
    for over in (
        dict(kv_bits=0),
        dict(attention_policy=""),
        dict(mtp_verify_scan=""),
        dict(kv_quant_scheme="uniform"),
    ):
        with pytest.raises(ValueError):
            make(**over, **{KEY: T})


# ================================================================== pass-through to the worker argv
GOLDEN_KW = dict(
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
V_KW = dict(
    kv_bits=4,
    kv_quant_scheme="turboquant",
    attention_policy="fused_v1",
    mtp_verify_scan="joint_v1",
    tq4_attention="m72_v1",
)


def cmd_for(monkeypatch, **extra):
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))
    return pm._build_command(ModelConfig(**GOLDEN_KW, **V_KW, **extra))


def new_options(with_key, without_key):
    """The argv tokens present with the key and absent without it (order-insensitive multiset difference)."""
    rest = list(without_key)
    added = []
    for tok in with_key:
        if tok in rest:
            rest.remove(tok)
        else:
            added.append(tok)
    assert not rest, rest  # nothing else disappears
    return added


# [invariant] with the key absent the V command is exactly what today builds (no flag, nothing moved)
def test_command_without_the_key_has_no_threshold_flag(monkeypatch):
    base = cmd_for(monkeypatch)
    assert WORKER_FLAG not in base
    bare = copy.copy(ModelConfig(**GOLDEN_KW, **V_KW))
    assert pm._build_command(bare) == base


# [new] the flag name: found from the argv (exactly one new option, whose value is T), then pinned to the constant
def test_the_flag_is_discovered_from_the_argv(monkeypatch):
    without = cmd_for(monkeypatch)
    with_key = cmd_for(monkeypatch, **{KEY: T})
    added = new_options(with_key, without)
    assert len(added) == 2 and added[0].startswith("--") and added[1] == str(T), added
    assert added[0] == WORKER_FLAG, (
        f"the worker flag is {added[0]!r}; adjust WORKER_FLAG (and the fork file's FLAG)"
    )


# [new] [fix] forwarding: the registry key reaches the worker argv once, with T, and nothing else changes
def test_registry_key_reaches_the_worker_argv(tmp_path, monkeypatch):
    model = load(tmp_path, monkeypatch, **YAML_FULL, **{KEY: T})
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", Path("/"))
    cmd = pm._build_command(model)
    assert cmd.count(WORKER_FLAG) == 1
    assert cmd[cmd.index(WORKER_FLAG) + 1] == str(T)
    # the companions the worker's own startup check needs travel too
    assert cmd[cmd.index("--tq4-attention") + 1] == "m72_v1"
    assert cmd[cmd.index("--mtp-verify-scan") + 1] == "joint_v1"
    rest = list(cmd)
    i = rest.index(WORKER_FLAG)
    del rest[i : i + 2]
    bare = copy.copy(model)
    setattr(
        bare, KEY, None
    )  # amended (delivery 3): None is the dataclass's absent spelling (0 is a refused value)
    assert rest == pm._build_command(bare)


# [new] the value is forwarded verbatim for other thresholds, as a decimal integer
@pytest.mark.parametrize("value", (2049, 8192, T, 131072))
def test_value_is_forwarded_verbatim(monkeypatch, value):
    cmd = cmd_for(monkeypatch, **{KEY: value})
    assert cmd[cmd.index(WORKER_FLAG) + 1] == str(value)


# [invariant] the flag is never emitted for a text model or with the key absent
def test_command_never_emits_the_flag_without_the_key(monkeypatch):
    monkeypatch.setattr(pm, "_MLX_LM_SERVER", Path("/"))
    assert WORKER_FLAG not in pm._build_command(ModelConfig(name="t", type="text", hf_path="x"))
    assert WORKER_FLAG not in cmd_for(monkeypatch)
