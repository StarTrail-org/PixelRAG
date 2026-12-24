import sys
from types import ModuleType, SimpleNamespace

from pixelrag_serve.adapters import merge_query_adapter


def test_query_adapter_is_loaded_into_inner_backbone(monkeypatch):
    inner = object()
    merged = object()
    outer = SimpleNamespace(model=inner)
    calls = []

    class FakePeftModel:
        @classmethod
        def from_pretrained(cls, base, adapter_path):
            calls.append((base, adapter_path))
            return SimpleNamespace(merge_and_unload=lambda: merged)

    fake_peft = ModuleType("peft")
    fake_peft.PeftModel = FakePeftModel
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    result = merge_query_adapter(outer, "/adapter")

    assert calls == [(inner, "/adapter")]
    assert result is outer
    assert outer.model is merged
