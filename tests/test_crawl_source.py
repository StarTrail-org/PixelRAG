"""Tests for the crawl source adapter (PR #105)."""

import functools
import http.server
import io
import sys
import threading
import urllib.request
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "index" / "src"))
from pixelrag_index.sources.crawl import CrawlSource


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def test_crawl_resolves_relative_links_against_the_redirected_page(tmp_path):
    """Relative links resolve against the page's final URL, as in a browser.

    The crawler fetches "/docs/" as "/docs", and the server redirects it back to
    "/docs/", so "intro.html" there is "/docs/intro.html", not "/intro.html".
    """
    (tmp_path / "docs" / "guide").mkdir(parents=True)
    (tmp_path / "docs" / "index.html").write_text(
        '<a href="intro.html">Intro</a> <a href="guide/">Guide</a>'
    )
    (tmp_path / "docs" / "intro.html").write_text("intro")
    (tmp_path / "docs" / "guide" / "index.html").write_text(
        '<a href="setup.html">Setup</a>'
    )
    (tmp_path / "docs" / "guide" / "setup.html").write_text("setup")

    handler = functools.partial(_QuietHandler, directory=str(tmp_path))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        urls = [doc.url for doc in CrawlSource(start_url=f"{base}/docs/", max_pages=10)]
    finally:
        server.shutdown()
        server.server_close()

    assert urls == [
        f"{base}/docs",
        f"{base}/docs/intro.html",
        f"{base}/docs/guide",
        f"{base}/docs/guide/setup.html",
    ]


@pytest.fixture
def serve(monkeypatch):
    """Answer every fetch from a dict of pages, following a dict of redirects."""

    def _serve(pages, redirects):
        class _Response(io.BytesIO):
            def __init__(self, url):
                super().__init__(pages[url].encode())
                self.geturl = lambda: url

        monkeypatch.setattr(
            urllib.request,
            "urlopen",
            lambda req, timeout: _Response(redirects.get(req.full_url, req.full_url)),
        )

    return _serve


def test_crawl_follows_a_start_url_redirected_to_another_host(serve):
    """example.com -> www.example.com: the site is the host that answered.

    Links to the host in start_url still belong to it as well.
    """
    serve(
        pages={
            "https://www.example.com/": '<a href="/about">About</a>'
            '<a href="https://example.com/contact">Contact</a>'
            '<a href="https://external.com/other">Other</a>',
            "https://www.example.com/about": '<a href="/team">Team</a>',
            "https://www.example.com/team": "team",
            "https://example.com/contact": "contact",
        },
        redirects={"https://example.com": "https://www.example.com/"},
    )
    assert [doc.url for doc in CrawlSource(start_url="https://example.com/")] == [
        "https://example.com",
        "https://www.example.com/about",
        "https://example.com/contact",
        "https://www.example.com/team",
    ]


def test_crawl_does_not_index_a_redirected_start_page_twice(serve):
    """The start page links to itself under the URL it was redirected to."""
    serve(
        pages={"https://www.example.com/en": '<a href="/en/">Home</a>'},
        redirects={"https://example.com": "https://www.example.com/en"},
    )
    source = CrawlSource(start_url="https://example.com/")
    assert [doc.url for doc in source] == ["https://example.com"]


def test_crawl_does_not_follow_a_later_page_off_the_site(serve):
    """Only the start URL can add a host; /jobs redirects to another site."""
    serve(
        pages={
            "https://example.com": '<a href="/jobs">Jobs</a>',
            "https://jobs.external.com/": '<a href="/openings">Openings</a>',
        },
        redirects={"https://example.com/jobs": "https://jobs.external.com/"},
    )
    source = CrawlSource(start_url="https://example.com/")
    assert [doc.url for doc in source] == [
        "https://example.com",
        "https://example.com/jobs",
    ]


def _mock_links(url):
    """Fake link graph for testing."""
    graph = {
        "https://example.com": [
            "/about",
            "/services",
            "/contact",
            "https://example.com/blog",
            "https://external.com/other",
            "/assets/logo.png",
            "/style.css",
            "/feed/",
            "/wp-json/api",
        ],
        "https://example.com/about": ["/team", "/about/history"],
        "https://example.com/services": ["/services/cloud", "/services/ai"],
        "https://example.com/blog": ["/blog/post-1", "/blog/post-2"],
        "https://example.com/about/history": ["/about/history/2020"],
    }
    return url, graph.get(url, [])


@pytest.fixture
def crawl_source():
    with patch("pixelrag_index.sources.crawl._fetch_links", side_effect=_mock_links):
        yield lambda **kwargs: CrawlSource(start_url="https://example.com/", **kwargs)


def test_crawl_discovers_links(crawl_source):
    """Crawler should discover pages reachable from start_url."""
    source = crawl_source(max_pages=50, max_depth=3)
    urls = [doc.url for doc in source]
    assert "https://example.com" in urls
    assert "https://example.com/about" in urls
    assert "https://example.com/services" in urls
    assert len(urls) > 1


def test_crawl_stays_on_domain(crawl_source):
    """External links should not be followed."""
    source = crawl_source(max_pages=50, max_depth=3)
    urls = [doc.url for doc in source]
    assert not any("external.com" in u for u in urls)


def test_crawl_respects_max_pages(crawl_source):
    """Should stop at max_pages limit."""
    source = crawl_source(max_pages=3, max_depth=5)
    assert len(source) == 3


def test_crawl_respects_max_depth(crawl_source):
    """Should not go deeper than max_depth."""
    source = crawl_source(max_pages=50, max_depth=1)
    urls = [doc.url for doc in source]
    # Depth 0 = start, depth 1 = direct links from start
    # /about/history is depth 2, should NOT be included
    assert "https://example.com/about/history" not in urls
    # /about is depth 1, should be included
    assert "https://example.com/about" in urls


def test_crawl_excludes_patterns(crawl_source):
    """Custom exclude_patterns should filter matching URLs."""
    source = crawl_source(max_pages=50, max_depth=3, exclude_patterns=["/blog"])
    urls = [doc.url for doc in source]
    assert not any("/blog" in u for u in urls)


def test_crawl_filters_assets(crawl_source):
    """Static assets (.png, .css, .js) should be skipped."""
    source = crawl_source(max_pages=50, max_depth=3)
    urls = [doc.url for doc in source]
    assert not any(u.endswith(".png") for u in urls)
    assert not any(u.endswith(".css") for u in urls)


def test_crawl_filters_feeds_and_api(crawl_source):
    """WordPress feeds and wp-json should be skipped."""
    source = crawl_source(max_pages=50, max_depth=3)
    urls = [doc.url for doc in source]
    assert not any("/feed" in u for u in urls)
    assert not any("/wp-json" in u for u in urls)


def test_url_not_mangled_by_config():
    """make_source must not mangle URLs with Path().expanduser()."""
    pytest.importorskip("yaml")
    from pixelrag_index.config import make_source

    config = {
        "source": {
            "type": "crawl",
            "start_url": "https://comprinno.net/",
            "max_pages": 1,
            "max_depth": 0,
        }
    }
    with patch("pixelrag_index.sources.crawl._fetch_links", return_value=("", [])):
        source = make_source(config)
    assert source.start_url == "https://comprinno.net"
    assert source.domain == "comprinno.net"
