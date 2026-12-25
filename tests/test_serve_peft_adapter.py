import sys
from types import ModuleType, SimpleNamespace

import pytest
from pixelrag_serve import adapters


@pytest.mark.parametrize("inner", [True, False])
def test_query_adapter_targets_the_matching_model(monkeypatch, inner):
    backbone = object()
    merged = object()
    outer = SimpleNamespace(model=backbone)
    key = "base_model.model.language_model.x" if inner else "base_model.model.model.x"
    calls = []

    class FakePeftModel:
        @classmethod
        def from_pretrained(cls, base, adapter_path):
            calls.append((base, adapter_path))
            return SimpleNamespace(merge_and_unload=lambda: merged)

    fake_peft = ModuleType("peft")
    fake_peft.PeftModel = FakePeftModel
    fake_peft.get_peft_model_state_dict = lambda model: {key: None}
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setattr(adapters, "_adapter_keys", lambda path: {key})

    result = adapters.merge_query_adapter(outer, "/adapter")

    assert calls == [(backbone if inner else outer, "/adapter")]
    assert (result.model if inner else result) is merged


def test_query_adapter_rejects_mismatched_weights(monkeypatch):
    fake_peft = ModuleType("peft")
    fake_peft.PeftModel = SimpleNamespace(from_pretrained=lambda *args: object())
    fake_peft.get_peft_model_state_dict = lambda model: {"expected": None}
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setattr(adapters, "_adapter_keys", lambda path: {"unknown"})
    with pytest.raises(ValueError, match="1 missing and 1 unexpected"):
        adapters.merge_query_adapter(SimpleNamespace(model=object()), "/adapter")


def _tiny_qwen():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    torch.manual_seed(0)
    rope = {"rope_type": "default", "rope_theta": 1e4, "mrope_section": [2, 1, 1]}
    config = transformers.Qwen3VLConfig(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "rope_scaling": rope,
            "rope_parameters": rope,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 32,
            "deepstack_visual_indexes": [0],
            "num_position_embeddings": 16,
        },
    )
    return transformers.Qwen3VLForConditionalGeneration(config).float().eval()


def _save_tiny_adapter(path, inner):
    model = _tiny_qwen()
    import torch
    from peft import LoraConfig, get_peft_model

    adapted = get_peft_model(
        model.model if inner else model,
        LoraConfig(r=4, target_modules=["q_proj", "qkv"]),
    )
    for name, param in adapted.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(param, std=0.5)
    adapted.save_pretrained(path)
    return adapted.merge_and_unload().state_dict()


@pytest.mark.parametrize("inner", [True, False])
def test_real_query_adapter_changes_text_and_vision(tmp_path, inner):
    torch = pytest.importorskip("torch")

    expected = _save_tiny_adapter(tmp_path, inner)
    result = adapters.merge_query_adapter(_tiny_qwen(), str(tmp_path)).state_dict()
    prefix = "model." if inner else ""
    for name, value in expected.items():
        torch.testing.assert_close(result[prefix + name], value)


def test_real_query_adapter_rejects_missing_weights(tmp_path):
    _save_tiny_adapter(tmp_path, True)
    from safetensors.torch import load_file, save_file

    path = tmp_path / "adapter_model.safetensors"
    weights = load_file(path)
    key = next(iter(weights))
    del weights[key]
    save_file(weights, path)
    with pytest.raises(ValueError, match="missing and 0 unexpected"):
        adapters.merge_query_adapter(_tiny_qwen(), str(tmp_path))
