"""hrefs are HTML, so their "&" is written "&amp;" — decode before resolving.

Escaping "&" in an attribute value is what the HTML spec asks for, so this is
the normal spelling of any link with two query parameters, not an edge case.
Left encoded it goes wrong two ways:

  "?page=2&amp;sort=date"  -> the server is asked for a parameter "amp;sort"
  "?q=a&#38;b"             -> _normalize reads the "#" as the fragment
                              delimiter and truncates the URL there, so the
                              "b" parameter is dropped before anything fetches it

Both end with the crawler indexing a page the site never linked to.
"""

import urllib.request

import pytest
from pixelrag_index.sources.crawl import CrawlSource, _fetch_links

BASE = "https://example.com/"


@pytest.fixture
def page(monkeypatch):
    """Serve one HTML body from every fetch."""

    def _serve(markup: str):
        class _Resp:
            def read(self):
                return markup.encode()

            def geturl(self):
                return BASE

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: _Resp())

    return _serve


def test_named_entity_becomes_a_real_ampersand(page):
    page('<a href="/blog?page=2&amp;sort=date">next</a>')
    assert _fetch_links(BASE)[1] == ["https://example.com/blog?page=2&sort=date"]


def test_numeric_entity_becomes_a_real_ampersand(page):
    page('<a href="/search?q=a&#38;b=2">next</a>')
    assert _fetch_links(BASE)[1] == ["https://example.com/search?q=a&b=2"]


def test_a_bare_ampersand_is_left_alone(page):
    # Invalid HTML but widespread; it already meant "&" and must stay one.
    page('<a href="/blog?page=2&sort=date">next</a>')
    assert _fetch_links(BASE)[1] == ["https://example.com/blog?page=2&sort=date"]


def test_links_without_entities_are_untouched(page):
    page('<a href="/plain">a</a><a href="/p%20q">b</a>')
    assert _fetch_links(BASE)[1] == [
        "https://example.com/plain",
        "https://example.com/p%20q",
    ]


def test_a_numeric_entity_no_longer_truncates_the_crawled_url(page):
    # The end-to-end shape: _normalize used to cut "?q=a&#38;b=2" at the "#",
    # queueing "?q=a&" — a different page, and the only one indexed.
    page('<a href="/search?q=a&#38;b=2">next</a>')
    urls = [d.url for d in CrawlSource(start_url=BASE, max_pages=10, max_depth=1)]
    assert "https://example.com/search?q=a&b=2" in urls
    assert not any(u.endswith("?q=a&") for u in urls)
