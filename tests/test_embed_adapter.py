"""`embed.adapter` must reach whichever embedder `pixelrag index build` runs (#257).

The paper applies the LoRA adapter to pages as well as queries, but the build
config had no field for one and embed_cpu, which handles cpu, mps and auto,
could not load one.

The pipeline tests need no torch. The embedder tests use a tiny randomly
initialised Qwen3-VL and a real PEFT adapter: no downloads.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pixelrag_index import pipelines
from pixelrag_index.sources import Document


def _embed_command(tmp_path, monkeypatch, embed_cfg):
    """Run build() with every stage stubbed; return the embed stage's command."""
    doc = Document(id="a", url="https://example.com/a")
    tile_dir = tmp_path / "tiles" / "0.png.tiles"
    tile_dir.mkdir(parents=True)
    # A matching manifest, so nothing is rendered.
    (tile_dir / "tiles.json").write_text(json.dumps({"url": doc.url, "tiles": []}))
    commands = {}
    monkeypatch.setattr(pipelines, "make_source", lambda config: iter([doc]))
    monkeypatch.setattr(
        pipelines.subprocess, "run", lambda cmd, check: commands.update({cmd[2]: cmd})
    )
    pipelines.build(
        {"source": {"type": "web"}, "output": str(tmp_path), "embed": embed_cfg}
    )
    (module,) = commands.keys() & {"pixelrag_embed.embed", "pixelrag_embed.embed_cpu"}
    return commands[module]


@pytest.mark.parametrize("device", ["cpu", "mps", "auto", "cuda"])
def test_build_passes_the_adapter_to_every_embedder(tmp_path, monkeypatch, device):
    cmd = _embed_command(
        tmp_path, monkeypatch, {"device": device, "adapter": "~/my-lora"}
    )
    # No shell expands ~ in a subprocess argument, so build has to.
    assert cmd[cmd.index("--adapter") + 1] == str(Path.home() / "my-lora")


@pytest.mark.parametrize("embed_cfg", [{}, {"adapter": None}])
def test_build_without_an_adapter_passes_none(tmp_path, monkeypatch, embed_cfg):
    cmd = _embed_command(tmp_path, monkeypatch, {"device": "cpu", **embed_cfg})
    assert "--adapter" not in cmd


def _tiny_model():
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


def _save_adapter(target, path):
    """Save an adapter for `target`; return the model with it attached."""
    import torch
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(
        target, LoraConfig(r=4, target_modules=["q_proj", "v_proj", "qkv"])
    )
    for name, param in model.named_parameters():
        if "lora_B" in name:  # zero-initialised, which would make it a no-op
            torch.nn.init.normal_(param, std=0.5)
    model.save_pretrained(path)
    return model.eval()


@pytest.mark.parametrize("trained_on", ["inner", "outer"])
def test_merge_applies_text_and_vision_weights(tmp_path, trained_on):
    """`inner` is Qwen3VLModel, which the published adapters were trained on."""
    trained = _tiny_model()
    from pixelrag_embed.embed import _merge_lora_adapter

    peft_model = _save_adapter(
        trained.model if trained_on == "inner" else trained, tmp_path
    )
    expected = peft_model.merge_and_unload().state_dict()
    base = _tiny_model().state_dict()

    merged = _merge_lora_adapter(_tiny_model(), str(tmp_path)).state_dict()

    prefix = "model." if trained_on == "inner" else ""
    assert merged.keys() == base.keys()
    for key, value in expected.items():
        np.testing.assert_allclose(merged[prefix + key], value, atol=1e-6)
    for part in ("self_attn.q_proj.weight", "attn.qkv.weight"):
        key = next(k for k in base if k.endswith(part))
        assert not np.allclose(merged[key], base[key])


def test_merge_rejects_an_adapter_that_does_not_fit(tmp_path):
    """PEFT only skips such keys, so the base model would be used unnoticed."""
    model = _tiny_model()
    from pixelrag_embed.embed import _merge_lora_adapter
    from safetensors.torch import load_file, save_file

    _save_adapter(_tiny_model().model, tmp_path)
    weights = tmp_path / "adapter_model.safetensors"
    state = {
        k.replace("language_model", "lm"): v for k, v in load_file(weights).items()
    }
    save_file(state, weights)

    with pytest.raises(ValueError, match="does not match the model"):
        _merge_lora_adapter(model, str(tmp_path))


def test_merge_rejects_an_adapter_with_missing_weights(tmp_path):
    """PEFT only warns, so one layer would keep its base weights."""
    model = _tiny_model()
    from pixelrag_embed.embed import _merge_lora_adapter
    from safetensors.torch import load_file, save_file

    _save_adapter(_tiny_model().model, tmp_path)
    weights = tmp_path / "adapter_model.safetensors"
    state = load_file(weights)
    target = next(k for k in state if "q_proj" in k).split(".lora_")[0]
    kept = {k: v for k, v in state.items() if not k.startswith(f"{target}.lora_")}
    assert len(state) - len(kept) == 2  # its lora_A and lora_B
    save_file(kept, weights)

    with pytest.raises(ValueError, match="2 missing and 0 unexpected"):
        _merge_lora_adapter(model, str(tmp_path))


def test_embed_cpu_cli_embeds_with_the_adapter(tmp_path, monkeypatch):
    trained = _tiny_model()
    import torch
    import transformers
    from pixelrag_embed import embed_cpu

    adapter = tmp_path / "adapter"
    peft_model = _save_adapter(trained.model, adapter)
    inputs = {
        "input_ids": torch.tensor([[5, 6, 7]]),
        "attention_mask": torch.ones(1, 3, dtype=torch.long),
    }

    class FakeProcessor:
        def apply_chat_template(self, conversation, **kwargs):
            return "prompt"

        def __call__(self, **kwargs):
            return inputs

    monkeypatch.setattr(
        transformers.AutoProcessor, "from_pretrained", lambda *a, **kw: FakeProcessor()
    )
    monkeypatch.setattr(
        transformers.Qwen3VLForConditionalGeneration,
        "from_pretrained",
        lambda *a, **kw: _tiny_model(),
    )
    tile_dir = tmp_path / "tiles" / "0.png.tiles"
    tile_dir.mkdir(parents=True)
    Image.new("RGB", (32, 48), "white").save(tile_dir / "chunk.png")
    (tile_dir / "chunks.json").write_text(
        json.dumps({"article_id": 0, "chunks": [{"file": "chunk.png"}]})
    )

    def embed(name, *extra):
        out = tmp_path / name
        args = ["--shard-dir", str(tile_dir.parent), "--output-dir", str(out)]
        argv = ["embed_cpu", *args, "--device", "cpu", *extra]
        monkeypatch.setattr(sys, "argv", argv)
        embed_cpu.main()
        with np.load(out / "shard_000.npz") as saved:
            return saved["embeddings"][0]

    with torch.no_grad():
        last = peft_model(**inputs).last_hidden_state[0, -1]
    expected = (last / last.norm()).numpy()

    np.testing.assert_allclose(
        embed("tuned", "--adapter", str(adapter)), expected, atol=2e-3
    )
    assert not np.allclose(embed("base"), expected, atol=2e-2)
