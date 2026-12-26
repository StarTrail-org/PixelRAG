"""A Markdown document's tiles show its images, so those are part of its source.

#261 re-renders a local document whose own bytes changed. A Markdown file's
capture also contains every image it embeds, so editing one of those changes what
the tile should show while leaving the document itself untouched — and the stale
tile is served with nothing logged, because a capture that exists and matches its
article is indistinguishable from a current one.
"""

import hashlib
import json
import sys
import types
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "index" / "src"))
from pixelrag_index import pipelines


def _doc(path, extension=".md"):
    return types.SimpleNamespace(
        id="doc",
        url=None,
        path=str(path),
        metadata={"type": "text", "extension": extension},
    )


def _digest_of_own_bytes(path):
    """The hash formula as it was before embedded images were folded in."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@pytest.mark.parametrize(
    "reference",
    [
        '<img src="chart.png">',  # raw HTML, which markdown passes through
        "<img src=chart.png>",  # ... spelled however the author wrote it
        "![a chart](chart.png)",  # markdown's own image syntax
        '![a chart](chart.png "Quarterly")',  # ... with a title after the path
        '<img src="chart%20copy.png">',  # percent-encoded name
    ],
)
def test_editing_an_embedded_image_changes_the_document_hash(tmp_path, reference):
    (tmp_path / "chart.png").write_bytes(b"first version")
    (tmp_path / "chart copy.png").write_bytes(b"first version")
    page = tmp_path / "report.md"
    page.write_text(f"# Q4\n\n{reference}\n")

    before = pipelines._source_hash(_doc(page))
    (tmp_path / "chart.png").write_bytes(b"a completely different chart")
    (tmp_path / "chart copy.png").write_bytes(b"a completely different chart")

    assert pipelines._source_hash(_doc(page)) != before


def test_the_next_build_re_renders_after_the_image_is_edited(tmp_path, monkeypatch):
    """End to end: the hash reaches the manifest and the next build acts on it."""
    from PIL import Image

    docs = tmp_path / "docs"
    docs.mkdir()
    # A real image: the folder is the source, so the chart is itself a document.
    Image.new("RGB", (32, 32), "red").save(docs / "chart.png")
    (docs / "report.md").write_text('# Q4\n\n<img src="chart.png">\n')
    monkeypatch.setitem(
        sys.modules, "markdown", types.SimpleNamespace(markdown=lambda t, **_: t)
    )

    rendered = []

    def fake_render_urls(urls, out_dir, *, stems, **kwargs):
        """Stand in for the renderer, leaving a capture the next run can reuse."""
        for url, stem in zip(urls, stems):
            rendered.append(Path(url2pathname(urlparse(url).path)).read_text())
            tile_dir = Path(out_dir) / f"{stem}.png.tiles"
            tile_dir.mkdir(parents=True, exist_ok=True)
            (tile_dir / "tile_0000.jpg").write_bytes(b"")
            (tile_dir / "tiles.json").write_text(
                json.dumps({"tiles": ["tile_0000.jpg"], "complete": True})
            )

    monkeypatch.setattr("pixelrag_render.render.render_urls", fake_render_urls)
    monkeypatch.setattr(pipelines.subprocess, "run", lambda *a, **k: None)

    config = {
        "source": {"type": "local", "path": str(docs)},
        "output": str(tmp_path / "index"),
    }
    pipelines.build(config)
    assert len(rendered) == 1

    # Nothing changed: the capture is reused.
    pipelines.build(config)
    assert len(rendered) == 1, "an unchanged document was re-rendered"

    # The chart is updated; the .md is not touched.
    Image.new("RGB", (32, 32), "blue").save(docs / "chart.png")
    pipelines.build(config)
    assert len(rendered) == 2, "an edited image did not trigger a re-render"


@pytest.mark.parametrize(
    "content",
    [
        "# Just text\n\nNothing embedded here.\n",
        '<img src="https://example.com/remote.png">\n',  # nothing local to hash
        "![anchor](#section)\n",
        '<img src="deleted.png">\n',  # the file is not there
        "[a link](other.md)\n",  # a link is not drawn into the capture
    ],
)
def test_a_document_with_no_embedded_image_keeps_its_previous_hash(tmp_path, content):
    """Manifests written before this change stay valid.

    The hash formula only changes for documents that actually embed something, so
    a corpus does not re-render wholesale on the first build after this lands.
    """
    (tmp_path / "other.md").write_text("elsewhere")
    page = tmp_path / "page.md"
    page.write_text(content)

    assert pipelines._source_hash(_doc(page)) == _digest_of_own_bytes(page)
