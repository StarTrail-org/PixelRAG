"""A local document edited in place must be re-rendered by the next build.

The tile cache used to be keyed on the document's path alone, so a rebuild after
an edit kept the old tiles and the index went on serving the old content.
"""

import json
import os
import sys
import types
from pathlib import Path

import pytest
from PIL import Image
from pixelrag_embed.chunk import chunk_article
from pixelrag_index import pipelines
from pixelrag_render import render

HOUR = 3600


@pytest.fixture
def library(tmp_path, monkeypatch):
    """A folder with one image document, and a build that stops after chunking."""

    def run_stage(cmd, *, check):
        if cmd[2] == "pixelrag_embed.chunk":
            for tile_dir in (tmp_path / "index" / "tiles").glob("*.png.tiles"):
                chunk_article(str(tile_dir))

    monkeypatch.setattr(pipelines.subprocess, "run", run_stage)
    docs = tmp_path / "docs"
    docs.mkdir()
    _draw(docs / "a.png", "red")
    return docs


def _draw(path, color):
    Image.new("RGB", (64, 64), color).save(path)


def _shift_mtime(path, seconds):
    mtime = path.stat().st_mtime + seconds
    os.utime(path, (mtime, mtime))


def _build(docs):
    pipelines.build(
        {
            "source": {"type": "local", "path": str(docs)},
            "output": str(docs.parent / "index"),
        }
    )
    return docs.parent / "index" / "tiles" / "0.png.tiles"


def _color(tile_dir):
    """Which document version the embedder would see."""
    r, _, b = Image.open(tile_dir / "chunk_0000_00.png").getpixel((32, 32))
    return "red" if r > b else "blue"


def _forget_hash(tile_dir):
    """Turn a capture into one made before hashes were recorded."""
    path = tile_dir / "tiles.json"
    manifest = json.loads(path.read_text())
    del manifest["source_hash"]
    path.write_text(json.dumps(manifest))


@pytest.mark.parametrize("mtime_shift", [HOUR, -HOUR])
def test_edited_document_is_rendered_again(library, mtime_shift):
    # The older mtime is what restoring a backup or `cp -p` leaves behind.
    assert _color(_build(library)) == "red"
    _draw(library / "a.png", "blue")
    _shift_mtime(library / "a.png", mtime_shift)
    assert _color(_build(library)) == "blue"


def test_touched_document_keeps_its_tiles(library):
    marker = _build(library) / "marker"  # a re-render replaces the directory
    marker.touch()
    _shift_mtime(library / "a.png", HOUR)
    _build(library)
    assert marker.exists()


@pytest.mark.parametrize("suffix", [".md", ".html", ".pdf"])
def test_every_document_type_is_checked_for_edits(library, monkeypatch, suffix):
    rendered = []

    def capture(source, output_dir, stem):
        rendered.append(stem)
        tile_dir = Path(output_dir) / f"{stem}.png.tiles"
        tile_dir.mkdir()
        _draw(tile_dir / "tile_0000.png", "red")
        manifest = {"url": source, "tiles": ["tile_0000.png"]}
        (tile_dir / "tiles.json").write_text(json.dumps(manifest))

    # `markdown` is not in the dev extra.
    monkeypatch.setitem(
        sys.modules, "markdown", types.SimpleNamespace(markdown=lambda t, **_: t)
    )
    monkeypatch.setattr(
        render,
        "render_urls",
        lambda urls, out, *, stems, **kwargs: capture(urls[0], out, stems[0]),
    )
    monkeypatch.setattr(
        render, "render_pdf", lambda path, out, *, stem: capture(path, out, stem)
    )
    (library / "a.png").unlink()
    # The space matters for HTML, which LocalSource yields as a file:// URL.
    doc = library / f"price list{suffix}"
    doc.write_text("$20")
    _build(library)
    _build(library)
    assert rendered == ["0"]
    doc.write_text("$35")
    _build(library)
    assert rendered == ["0", "0"]


def test_capture_without_a_hash_is_judged_by_mtime(library):
    tile_dir = _build(library)
    _forget_hash(tile_dir)
    marker = tile_dir / "marker"  # a re-render replaces the directory
    marker.touch()

    _shift_mtime(library / "a.png", -HOUR)
    _build(library)
    assert marker.exists()
    assert "source_hash" in json.loads((tile_dir / "tiles.json").read_text())

    _forget_hash(tile_dir)
    _draw(library / "a.png", "blue")
    _shift_mtime(library / "a.png", HOUR)
    assert _color(_build(library)) == "blue"


@pytest.mark.parametrize("has_hash", [True, False])
def test_failed_rerender_keeps_the_old_tiles_and_tries_again(
    library, has_hash, monkeypatch
):
    tile_dir = _build(library)
    if not has_hash:
        _forget_hash(tile_dir)
    _draw(library / "a.png", "blue")
    _shift_mtime(library / "a.png", HOUR)

    def disk_full(*args, **kwargs):
        raise OSError("no space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(Image.Image, "save", disk_full)
        assert _color(_build(library)) == "red"
    # Nothing was edited since: the old tiles must not have taken the new hash.
    assert _color(_build(library)) == "blue"


@pytest.mark.parametrize("replace_source", [True, False])
def test_interrupted_rerender_checks_which_document_still_owns_the_slot(
    library, monkeypatch, replace_source
):
    original = library / "a.png"
    tile_dir = _build(library)
    assert _color(tile_dir) == "red"
    _draw(original, "blue")

    # Stop after setting the previous capture aside but before writing its replacement.
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Image.Image, "save", interrupt)
        with pytest.raises(KeyboardInterrupt):
            _build(library)
    assert (tile_dir.with_name("0.png.tiles.incomplete") / "tiles.json").is_file()

    if replace_source:
        original.rename(library / "b.png")

    def disk_full(*args, **kwargs):
        raise OSError("no space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(Image.Image, "save", disk_full)
        _build(library)

    if replace_source:
        assert not (tile_dir / "tiles.json").exists()
        assert not (tile_dir / "chunks.json").exists()
    else:
        assert _color(tile_dir) == "red"

    assert _color(_build(library)) == "blue"


@pytest.mark.parametrize("limit", [None, 1])
def test_rebuild_does_not_index_its_own_images(library, monkeypatch, limit):
    monkeypatch.chdir(library.parent)
    (library / "a.png").rename("z.png")
    config = {"source": {"type": "local", "path": "."}}

    for _ in range(3):
        pipelines.build(config, limit=limit)
        articles = json.loads(Path("index/articles.json").read_text())
        assert [article["url"] for article in articles] == ["z.png"]


def test_only_exclude_the_configured_tile_directory(library):
    output = library / "custom"
    for parent in (output, library):
        (parent / "tiles").mkdir(parents=True)
        _draw(parent / "tiles" / "photo.png", "blue")
    config = {"source": {"path": str(library)}, "output": str(output)}
    source = pipelines.make_source(config)
    assert [doc.id for doc in source] == ["a", "photo"]
    assert len(source) == 2
