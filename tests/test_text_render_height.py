"""A short .md/.txt document must be captured at the height of its content.

Without a doctype on the pipeline's HTML template, Chrome renders in quirks mode
and a one-line note is measured as tall as the capture viewport.
"""

import json
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "index" / "src"))
from pixelrag_index import pipelines


@pytest.mark.parametrize("name", ["note.md", "note.txt"])
def test_short_text_document_is_one_chunk_tall(tmp_path, monkeypatch, name):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / name).write_text("Refunds are issued within 14 days of purchase.\n")
    # `markdown` is not in the dev extra; a pass-through is enough for one line.
    monkeypatch.setitem(
        sys.modules,
        "markdown",
        types.SimpleNamespace(markdown=lambda t, **_: f"<p>{t}</p>"),
    )
    # Render for real (Stage 1); skip chunking, embedding and index building.
    monkeypatch.setattr(pipelines.subprocess, "run", lambda *a, **k: None)

    out = tmp_path / "index"
    pipelines.build(
        {"source": {"type": "local", "path": str(docs)}, "output": str(out)}
    )

    manifest = json.loads((out / "tiles" / "0.png.tiles" / "tiles.json").read_text())
    assert manifest["page_height"] < 1024, (
        "a one-line note should fit in a single 1024px chunk, not fill the "
        f"{manifest['tile_height']}px capture viewport: {manifest}"
    )
