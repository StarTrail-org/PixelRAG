"""`embed.instruction` must reach whichever embedder `pixelrag index build` runs.

#263 gave the build config an `adapter` field so the published LoRA can be applied
to pages. The instruction it was evaluated with has no such field: both embedders
take `--instruction`, but `build` never passes it, and an unused key in the config
is dropped without a word (`load_config` validates nothing).

That matters because pages and queries are comparable only when both were embedded
under the same system prompt. The defaults do match — embedder and serve share
`DEFAULT_INSTRUCTION` — so this only bites the setup #263 enabled: `eval/reproduce.sh`
queries the LoRA serve with "Retrieve images or text relevant to the user's query.",
while an index built from the config used "Represent the user's input."
"""

import json
from pathlib import Path

import pytest
from pixelrag_index import pipelines
from pixelrag_index.sources import Document

# What eval/reproduce.sh passes as --query-instruction for the pixel and LoRA cells.
EVAL_INSTRUCTION = "Retrieve images or text relevant to the user's query."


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
def test_build_passes_the_instruction_to_every_embedder(tmp_path, monkeypatch, device):
    cmd = _embed_command(
        tmp_path,
        monkeypatch,
        # Alongside the adapter, which is how the paper's setup uses it.
        {"device": device, "adapter": "~/my-lora", "instruction": EVAL_INSTRUCTION},
    )
    assert cmd[cmd.index("--instruction") + 1] == EVAL_INSTRUCTION
    assert cmd[cmd.index("--adapter") + 1] == str(Path.home() / "my-lora")


@pytest.mark.parametrize("embed_cfg", [{}, {"instruction": None}, {"instruction": ""}])
def test_build_without_an_instruction_leaves_the_embedder_default(
    tmp_path, monkeypatch, embed_cfg
):
    """An absent field must not become an empty system prompt."""
    cmd = _embed_command(tmp_path, monkeypatch, {"device": "cpu", **embed_cfg})
    assert "--instruction" not in cmd


@pytest.mark.parametrize("device", ["cpu", "mps", "auto", "cuda"])
def test_build_passes_max_chunk_width_to_embedder(tmp_path, monkeypatch, device):
    cmd = _embed_command(
        tmp_path, monkeypatch, {"device": device, "max_chunk_width": 1400}
    )
    assert cmd[cmd.index("--max-chunk-width") + 1] == "1400"


@pytest.mark.parametrize("width", [0, -1, 27, 875.5, True])
def test_build_rejects_invalid_width_before_rendering(tmp_path, monkeypatch, width):
    with pytest.raises(ValueError, match="max_chunk_width"):
        _embed_command(tmp_path, monkeypatch, {"max_chunk_width": width})
