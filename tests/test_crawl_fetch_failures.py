"""A crawl that cannot read a page must say so.

`_fetch_links` returns [] for a page with no links *and* for a page it could
not read, and the caller cannot tell those apart — so an unreachable site used
to log "discovered 1 pages" at INFO with the cause (DNS failure, refused
connection, a start_url with no scheme) swallowed by a bare `except Exception`.
The build then renders and embeds that one URL.

The one page is still yielded: the renderer is Chrome, not urllib, so a page
urllib is refused may render fine. Only the cause has to be visible.
"""

import logging
import urllib.error
import urllib.request

import pytest
from pixelrag_index.sources.crawl import CrawlSource, _fetch_links, _safe_url

START = "https://unreachable.invalid/"


@pytest.fixture
def unreachable(monkeypatch):
    """Every fetch fails the way an unresolvable host does."""

    def boom(*a, **kw):
        raise urllib.error.URLError("[Errno 8] nodename nor servname provided")

    monkeypatch.setattr(urllib.request, "urlopen", boom)


@pytest.fixture
def empty_page(monkeypatch):
    """Every fetch succeeds and returns HTML with no links."""

    class _Resp:
        def read(self):
            return b"<html><body><p>no links here</p></body></html>"

        def geturl(self):
            # #224 resolves relative links against the page's final URL.
            return START

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: _Resp())


def test_unreadable_page_reports_the_cause(unreachable, caplog):
    with caplog.at_level(logging.WARNING, logger="pixelrag_index.sources.crawl"):
        assert _fetch_links(START) == (START, [])
    assert START in caplog.text
    # The cause, not just the fact — this is what distinguishes it from a
    # site that genuinely has one page.
    assert "nodename nor servname" in caplog.text


def test_a_page_with_no_links_is_not_reported_as_a_failure(empty_page, caplog):
    with caplog.at_level(logging.WARNING, logger="pixelrag_index.sources.crawl"):
        assert _fetch_links(START) == (START, [])
    assert caplog.text == ""


def test_crawl_of_an_unreachable_site_explains_the_single_page(unreachable, caplog):
    with caplog.at_level(logging.WARNING, logger="pixelrag_index.sources.crawl"):
        source = CrawlSource(start_url=START, max_pages=50)
    # Behaviour preserved: the start page is still offered to the renderer.
    assert [d.url for d in source] == ["https://unreachable.invalid"]
    # ...but "discovered 1 pages" is no longer the only thing in the log.
    assert "Could not read links" in caplog.text


def test_start_url_without_a_scheme_reports_the_cause(caplog):
    # A plausible pixelrag.yaml typo: start_url: example.com. netloc comes back
    # empty, so stay_on_domain can match nothing either. No patch needed and no
    # network reached: urllib rejects the URL before opening a connection.
    with caplog.at_level(logging.WARNING, logger="pixelrag_index.sources.crawl"):
        source = CrawlSource(start_url="example.com", max_pages=50)
    assert source.domain == ""
    assert "unknown url type" in caplog.text


# --- the warning must not carry credentials into the build log ---------------
#
# A crawl URL comes from an href on a crawled page or from start_url, so it can
# hold basic-auth credentials or a signed query. urllib also quotes the URL it
# was handed inside some of these messages, so the cause needs redacting too,
# not just the URL being logged.

SECRET = "https://alice:hunter2@private.invalid/docs?token=SIGNED&a=1"


def test_warning_keeps_host_and_path_but_drops_the_secrets(unreachable, caplog):
    with caplog.at_level(logging.WARNING, logger="pixelrag_index.sources.crawl"):
        _fetch_links(SECRET)
    assert "private.invalid/docs" in caplog.text  # still diagnosable
    for secret in ("hunter2", "alice", "SIGNED", "token="):
        assert secret not in caplog.text


def test_the_cause_is_redacted_too(caplog):
    # urllib puts the URL straight into this one: "unknown url type: '...'".
    with caplog.at_level(logging.WARNING, logger="pixelrag_index.sources.crawl"):
        _fetch_links("example.com?token=SIGNED")
    assert "unknown url type" in caplog.text  # cause still named
    assert "SIGNED" not in caplog.text


def test_a_password_quoted_inside_the_cause_is_redacted(caplog):
    # "nonnumeric port: 'hunter2@private.invalid'" — the password appears in
    # the message without the rest of the URL around it.
    with caplog.at_level(logging.WARNING, logger="pixelrag_index.sources.crawl"):
        _fetch_links("https://alice:hunter2@private.invalid:notaport/p")
    assert "hunter2" not in caplog.text


@pytest.mark.parametrize(
    "url,expected",
    [
        (SECRET, "https://private.invalid/docs"),
        ("https://h.invalid:8443/a/b?q=1#frag", "https://h.invalid:8443/a/b"),
        ("example.com", "example.com"),  # no scheme: still says something useful
        ("http://[::1", "<unparseable url>"),
    ],
)
def test_safe_url(url, expected):
    assert _safe_url(url) == expected
