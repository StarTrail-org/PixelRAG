from pathlib import Path
from runpy import run_path

import pytest

MODEL_CONFIG = run_path(
    str(Path(__file__).parents[1] / "eval" / "lib" / "model_config.py")
)
get_model_config = MODEL_CONFIG["get_model_config"]


@pytest.mark.parametrize(
    ("model_name", "model_id"),
    [
        ("MiniMax/MiniMax-M4", "MiniMax-M4"),
        ("MiniMax-M3.1-Flash", "MiniMax-M3.1-Flash"),
        ("MiniMax/MiniMax-M3.1-Flash", "MiniMax-M3.1-Flash"),
        ("minimax-m3.1-flash", "MiniMax-M3.1-Flash"),
        ("MiniMax-M3", "MiniMax-M3"),
        ("MiniMax/MiniMax-M3", "MiniMax-M3"),
        ("MiniMax-M2.7", "MiniMax-M2.7"),
        ("MiniMax/MiniMax-M2.7", "MiniMax-M2.7"),
    ],
)
def test_minimax_model_config_uses_canonical_model_id(
    monkeypatch, model_name, model_id
):
    monkeypatch.delenv("MINIMAX_API_REGION", raising=False)
    monkeypatch.delenv("MINIMAX_API_BASE", raising=False)
    monkeypatch.delenv("MINIMAX_ANTHROPIC_API_BASE", raising=False)
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    monkeypatch.setenv("API_KEY", "fallback-key")

    config = get_model_config(model_name)

    assert config["api_base"] == "https://api.minimax.io/v1"
    assert config["anthropic_api_base"] == "https://api.minimax.io/anthropic"
    assert config["api_key"] == "fallback-key"
    assert config["model"] == model_id


@pytest.mark.parametrize(
    ("region", "openai_base", "anthropic_base"),
    [
        (
            "global_en",
            "https://api.minimax.io/v1",
            "https://api.minimax.io/anthropic",
        ),
        (
            "cn_zh",
            "https://api.minimaxi.com/v1",
            "https://api.minimaxi.com/anthropic",
        ),
    ],
)
def test_minimax_model_config_selects_regional_endpoints(
    monkeypatch, region, openai_base, anthropic_base
):
    monkeypatch.setenv("MINIMAX_API_REGION", region)
    monkeypatch.delenv("MINIMAX_API_BASE", raising=False)
    monkeypatch.delenv("MINIMAX_ANTHROPIC_API_BASE", raising=False)

    config = get_model_config("MiniMax-M3")

    assert config["api_base"] == openai_base
    assert config["anthropic_api_base"] == anthropic_base


def test_minimax_model_config_supports_endpoint_and_key_overrides(monkeypatch):
    monkeypatch.setenv("MINIMAX_API_BASE", "https://gateway.example/openai")
    monkeypatch.setenv(
        "MINIMAX_ANTHROPIC_API_BASE", "https://gateway.example/anthropic"
    )
    monkeypatch.setenv("MINIMAX_API_KEY", "provider-key")

    config = get_model_config("MiniMax-M3")

    assert config["api_base"] == "https://gateway.example/openai"
    assert config["anthropic_api_base"] == "https://gateway.example/anthropic"
    assert config["api_key"] == "provider-key"


@pytest.mark.parametrize(
    ("model_name", "context_window", "modalities", "thinking", "pricing"),
    [
        (
            "MiniMax-M3",
            1_000_000,
            ["text", "image", "video"],
            ["adaptive", "disabled"],
            {"input": 0.3, "output": 1.2, "cache_read": 0.06, "cache_write": None},
        ),
        (
            "MiniMax-M3.1-Flash",
            1_000_000,
            ["text", "image", "video"],
            ["adaptive"],
            {"input": 0.15, "output": 0.6, "cache_read": 0.015, "cache_write": None},
        ),
        (
            "MiniMax-M2.7",
            204_800,
            ["text"],
            ["always_on"],
            {"input": 0.3, "output": 1.2, "cache_read": 0.06, "cache_write": 0.375},
        ),
    ],
)
def test_minimax_model_config_exposes_current_metadata(
    model_name, context_window, modalities, thinking, pricing
):
    config = get_model_config(model_name)

    assert config["context_window"] == context_window
    assert config["input_modalities"] == modalities
    assert config["thinking"] == thinking
    assert config["pricing_usd_per_million_tokens"] == pricing


def test_minimax_current_catalog_and_legacy_resolution():
    assert list(MODEL_CONFIG["MINIMAX_MODELS"].values()) == [
        "MiniMax-M4",
        "MiniMax-M3.1-Flash",
        "MiniMax-M3",
    ]
    assert get_model_config("MiniMax-M2.7")["model"] == "MiniMax-M2.7"
    m4 = get_model_config("MiniMax-M4")
    assert m4["context_window"] == 1_000_000
    assert m4["max_output_tokens"] == 262_144
    assert m4["pricing_usd_per_million_tokens"]["output"] == 3.10
    flash = get_model_config("MiniMax-M3.1-Flash")
    assert flash["max_output_tokens"] == 524_288
    assert flash["reasoning_effort"] == ["low", "medium", "high", "xhigh", "max"]
    assert flash["default_reasoning_effort"] == "max"
    assert get_model_config("MiniMax-M3")[
        "long_context_pricing_usd_per_million_tokens"
    ] == {
        "input_range": ">512k",
        "input": 0.6,
        "output": 2.4,
        "cache_read": 0.12,
        "cache_write": None,
    }


def test_minimax_model_config_rejects_unknown_region(monkeypatch):
    monkeypatch.setenv("MINIMAX_API_REGION", "unknown")
    monkeypatch.delenv("MINIMAX_API_BASE", raising=False)
    monkeypatch.delenv("MINIMAX_ANTHROPIC_API_BASE", raising=False)

    with pytest.raises(ValueError, match="Unsupported MINIMAX_API_REGION"):
        get_model_config("MiniMax-M3")


def test_minimax_model_config_does_not_match_unregistered_models(monkeypatch):
    monkeypatch.setenv("API_BASE", "http://localhost:9000/v1")

    config = get_model_config("MiniMax-M2.7-highspeed")

    assert config["api_base"] == "http://localhost:9000/v1"
    assert config["model"] == "MiniMax-M2.7-highspeed"


def test_minimax_model_config_skips_region_when_both_bases_are_overridden(
    monkeypatch,
):
    """An unsupported region is irrelevant when nothing reads it.

    The README offers the two base variables as independent overrides for
    gateways and proxies. Validating the region before applying them made that
    untrue: a deployment that pinned both endpoints still had to name a region
    from a list it was not using.
    """
    monkeypatch.setenv("MINIMAX_API_REGION", "eu")
    monkeypatch.setenv("MINIMAX_API_BASE", "https://gateway.internal/openai")
    monkeypatch.setenv(
        "MINIMAX_ANTHROPIC_API_BASE", "https://gateway.internal/anthropic"
    )

    config = get_model_config("MiniMax-M3")

    assert config["api_base"] == "https://gateway.internal/openai"
    assert config["anthropic_api_base"] == "https://gateway.internal/anthropic"


def test_minimax_model_config_overrides_one_base_and_keeps_the_region_for_the_other(
    monkeypatch,
):
    """ "Independent" has to mean per-variable, not all-or-nothing."""
    monkeypatch.setenv("MINIMAX_API_REGION", "cn_zh")
    monkeypatch.setenv("MINIMAX_API_BASE", "https://gateway.internal/openai")
    monkeypatch.delenv("MINIMAX_ANTHROPIC_API_BASE", raising=False)

    config = get_model_config("MiniMax-M3")

    assert config["api_base"] == "https://gateway.internal/openai"
    assert config["anthropic_api_base"] == "https://api.minimaxi.com/anthropic"


def test_minimax_model_registered_without_metadata_still_resolves(monkeypatch):
    """Registering a model must not require remembering a second dict.

    MINIMAX_MODELS and MINIMAX_MODEL_METADATA are separate mappings with
    nothing keeping them in sync, and the metadata splat indexed the second
    directly -- so adding a model to the first alone raised KeyError for every
    caller of that model. Nothing reads the metadata anyway: run_bench.py, the
    only consumer, uses api_base, api_key and model.
    """
    monkeypatch.delenv("MINIMAX_API_REGION", raising=False)
    monkeypatch.delenv("MINIMAX_API_BASE", raising=False)
    monkeypatch.delenv("MINIMAX_ANTHROPIC_API_BASE", raising=False)
    monkeypatch.setitem(MODEL_CONFIG["MINIMAX_MODELS"], "minimax-test", "MiniMax-Test")
    config = get_model_config("MiniMax-Test")

    assert config["model"] == "MiniMax-Test"
    assert config["api_base"] == "https://api.minimax.io/v1"
    assert config["anthropic_api_base"] == "https://api.minimax.io/anthropic"
    assert "context_window" not in config


def test_orcarouter_model_config_uses_the_gateway_default(monkeypatch):
    """The branch referenced a constant that was never defined.

    `os.getenv("ORCAROUTER_API_BASE", ORCAROUTER_API_BASE)` raised NameError for
    every model routed through the gateway, so the provider could not be used at
    all -- and ruff's F821 failed the lint gate for the whole repo.
    """
    monkeypatch.delenv("ORCAROUTER_API_BASE", raising=False)
    monkeypatch.delenv("ORCAROUTER_API_KEY", raising=False)
    monkeypatch.setenv("API_KEY", "fallback-key")

    config = get_model_config("anthropic/claude-opus-4-8-orcarouter")

    assert config["api_base"] == "https://api.orcarouter.ai/v1"
    assert config["api_key"] == "fallback-key"
    assert config["model"] == "anthropic/claude-opus-4-8-orcarouter"


def test_orcarouter_model_config_supports_endpoint_and_key_overrides(monkeypatch):
    monkeypatch.setenv("ORCAROUTER_API_BASE", "https://gateway.internal/v1")
    monkeypatch.setenv("ORCAROUTER_API_KEY", "sk-orca")

    config = get_model_config("gpt-4o-orcarouter")

    assert config["api_base"] == "https://gateway.internal/v1"
    assert config["api_key"] == "sk-orca"


def test_orcarouter_branch_does_not_capture_unrelated_models(monkeypatch):
    """`"orcarouter" in model_lower` is a substring match; keep it narrow."""
    monkeypatch.setenv("API_BASE", "http://localhost:9000/v1")

    config = get_model_config("Qwen/Qwen3-VL-4B-Instruct")

    assert config["api_base"] == "http://localhost:9000/v1"
