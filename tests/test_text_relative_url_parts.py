"""Local Markdown resources retain URL query and fragment components."""

import sys
import types
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "index" / "src"))
from pixelrag_index import pipelines


@pytest.mark.parametrize(
    ("source", "filename", "expected_suffix"),
    [
        ("diagram.svg#detail", "diagram.svg", "#detail"),
        ("diagram%23v.svg#detail", "diagram#v.svg", "#detail"),
        (
            "diagram.svg?version=2&amp;mode=dark#detail",
            "diagram.svg",
            "?version=2&amp;mode=dark#detail",
        ),
    ],
)
def test_relative_image_url_parts(
    tmp_path, monkeypatch, source, filename, expected_suffix
):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "page.md").write_text(f'<img src="{source}">')
    (docs / filename).write_text("<svg/>")
    monkeypatch.setitem(
        sys.modules, "markdown", types.SimpleNamespace(markdown=lambda t, **_: t)
    )
    pages = []

    def fake_render_urls(urls, *args, **kwargs):
        pages.extend(Path(url2pathname(urlparse(u).path)).read_text() for u in urls)

    monkeypatch.setattr("pixelrag_render.render.render_urls", fake_render_urls)
    monkeypatch.setattr(pipelines.subprocess, "run", lambda *a, **k: None)
    pipelines.build(
        {
            "source": {"type": "local", "path": str(docs)},
            "output": str(tmp_path / "index"),
        }
    )
    expected = (docs / filename).resolve().as_uri() + expected_suffix
    assert f'<img src="{expected}">' in pages[0]


@pytest.mark.parametrize(
    "source", ["//cdn.example/diagram.svg", "mailto:a@example.com", "#section"]
)
def test_nonlocal_urls_are_preserved(tmp_path, monkeypatch, source):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "page.md").write_text(f'<a href="{source}">link</a>')
    monkeypatch.setitem(
        sys.modules, "markdown", types.SimpleNamespace(markdown=lambda t, **_: t)
    )
    pages = []

    def fake_render_urls(urls, *args, **kwargs):
        pages.extend(Path(url2pathname(urlparse(u).path)).read_text() for u in urls)

    monkeypatch.setattr("pixelrag_render.render.render_urls", fake_render_urls)
    monkeypatch.setattr(pipelines.subprocess, "run", lambda *a, **k: None)
    pipelines.build(
        {
            "source": {"type": "local", "path": str(docs)},
            "output": str(tmp_path / "index"),
        }
    )
    assert f'<a href="{source}">link</a>' in pages[0]
