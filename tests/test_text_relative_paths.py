"""Relative links in .md files are URLs, so they must be decoded before use."""

import sys
import types
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "index" / "src"))
from pixelrag_index import pipelines


@pytest.mark.parametrize(
    "src, filename",
    [
        ("my%20chart.png", "my chart.png"),
        ("caf%C3%A9.png", "café.png"),
        # python-markdown writes "&" in a link as "&amp;"
        ("R&amp;D.png", "R&D.png"),
    ],
)
def test_encoded_relative_src_points_at_the_file(tmp_path, monkeypatch, src, filename):
    docs = tmp_path / "docs"
    docs.mkdir()
    # Raw HTML passes through markdown unchanged; `markdown` is not in the dev extra.
    (docs / "page.md").write_text(f'<img src="{src}">')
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

    assert f'<img src="{(docs / filename).resolve().as_uri()}">' in pages[0]


def test_only_attributes_inside_tags_are_rewritten(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    # What python-markdown emits for inline code and prose: the angle brackets
    # are escaped but the quotes are not, so this text looks like an attribute.
    text = (
        '<p>Use <code>&lt;img src="chart.png"&gt;</code> or '
        "<code>&lt;a href='guide.html'&gt;</code>, then set src=\"logo.png\".</p>"
    )
    (docs / "page.md").write_text(text + "<img alt='a > b' src=\"real.png\">")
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

    assert text in pages[0]
    uri = (docs / "real.png").resolve().as_uri()
    assert f"<img alt='a > b' src=\"{uri}\">" in pages[0]


@pytest.mark.parametrize(
    "template",
    [
        """<div title="literal src='code.png'">hello</div>""",
        """<div data-example='set href="guide.html" here'>hello</div>""",
        """<img alt="literal src='code.png'" src="{uri}">""",
    ],
)
def test_text_inside_other_attribute_values_is_not_rewritten(
    tmp_path, monkeypatch, template
):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "page.md").write_text(template.format(uri="real.png"))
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

    assert template.format(uri=(docs / "real.png").resolve().as_uri()) in pages[0]


@pytest.mark.parametrize(
    "markup, expected",
    [
        # Unquoted values are legal HTML and common in hand-written tags. The
        # resolved URI is quoted on the way out, which is what HTML wants.
        ("<img src=chart.png>", '<img src="{uri}">'),
        # Attribute and tag names are case-insensitive in HTML.
        ('<IMG SRC="chart.png">', '<IMG SRC="{uri}">'),
        ('<img SRC="chart.png">', '<img SRC="{uri}">'),
        ("<a HREF=chart.png>x</a>", '<a HREF="{uri}">x</a>'),
        # Whitespace is allowed around the `=`; the rewrite normalises it away,
        # which is invisible once the tag is rendered.
        ('<img src = "chart.png">', '<img src="{uri}">'),
    ],
)
def test_attribute_spellings_html_allows_are_rewritten(
    tmp_path, monkeypatch, markup, expected
):
    """Raw HTML reaches the rewrite spelled however its author wrote it.

    python-markdown passes raw HTML through verbatim, and the page is rendered from
    a temp directory — so a spelling the rewrite does not recognise leaves a relative
    path that resolves nowhere, and the tile is embedded with the image missing.
    """
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "page.md").write_text(markup)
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

    uri = (docs / "chart.png").resolve().as_uri()
    assert expected.format(uri=uri) in pages[0]
