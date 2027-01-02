"""The ZIM-derived caches must not outlive the ZIM they were built from.

`KiwixSource` caches two scans beside the ZIM, as `<zim>.articles.json` and
`<zim>.redirects.json`, keyed on the file's *path*. Refreshing a dump in place —
same filename, new content, which is how a periodic Wikipedia dump arrives —
leaves both caches sitting next to it, and nothing checks them against the file.

Two things then go wrong, neither of which raises:

* the article list names paths the new ZIM may not have, and kiwix-serve answers
  a missing path with a 404 body, which renders and chunks like any other short
  page (the reasoning `_require_kiwix_book` already spells out);
* the redirect cache keys *positions in the article list*, not anything stable,
  so once the list is rebuilt those positions land on whatever now occupies them
  and `__iter__` skips the wrong articles.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "index" / "src"))
from pixelrag_index.sources.kiwix import KiwixSource


class FakeArchive:
    """Stands in for libzim.reader.Archive: only entry_count is read here."""

    def __init__(self, entry_count):
        self.entry_count = entry_count


class NoServeManager:
    """__del__ calls close(), which stops the serve manager. Nothing to stop."""

    def stop(self):
        pass


def _source(tmp_path, entry_count):
    """A KiwixSource with just the cache machinery wired up.

    Built without __init__ on purpose: that resolves a ZIM and starts
    kiwix-serve instances, neither of which the cache logic touches.
    """
    src = object.__new__(KiwixSource)
    src.zim_path = tmp_path / "wikipedia.zim"
    src.zim_path.write_bytes(b"not really a zim")
    src._zim = FakeArchive(entry_count)
    src._article_paths = None
    src._redirect_ids = None
    src._serve_manager = NoServeManager()
    return src


ARTICLES = ["Albatross", "Bee", "Cormorant"]


def test_a_cache_is_reused_while_the_zim_is_the_same(tmp_path):
    src = _source(tmp_path, entry_count=1000)
    src._save_article_cache(ARTICLES)

    reread = _source(tmp_path, entry_count=1000)
    assert reread._load_article_cache() == ARTICLES


def test_a_replaced_zim_invalidates_the_article_cache(tmp_path):
    src = _source(tmp_path, entry_count=1000)
    src._save_article_cache(ARTICLES)

    # Same path, new dump: more entries than the cache was built from.
    refreshed = _source(tmp_path, entry_count=1200)
    assert refreshed._load_article_cache() is None


def test_a_replaced_zim_invalidates_the_redirect_cache_too(tmp_path):
    """Both caches must go together — the redirect keys index the article list."""
    src = _source(tmp_path, entry_count=1000)
    redirects = {"1": "Bumblebee"}
    src._write_zim_cache(src._redirects_cache_path(), redirects)
    assert (
        _source(tmp_path, entry_count=1000)._read_zim_cache(src._redirects_cache_path())
        == redirects
    )

    refreshed = _source(tmp_path, entry_count=1200)
    assert refreshed._read_zim_cache(refreshed._redirects_cache_path()) is None


def test_a_cache_without_a_stamp_is_rebuilt_once(tmp_path):
    """Caches written before the stamp existed cannot be checked, so they go."""
    src = _source(tmp_path, entry_count=1000)
    src._cache_path().write_text(json.dumps(ARTICLES))  # the old bare-list format

    assert src._load_article_cache() is None


@pytest.mark.parametrize("junk", ["", "{", '{"entry_count": 1000, truncated'])
def test_an_unreadable_cache_is_rebuilt_rather_than_raising(tmp_path, junk):
    src = _source(tmp_path, entry_count=1000)
    src._cache_path().write_text(junk)

    assert src._load_article_cache() is None


def test_the_stamp_survives_a_round_trip_through_disk(tmp_path):
    src = _source(tmp_path, entry_count=1000)
    src._save_article_cache(ARTICLES)

    envelope = json.loads(src._cache_path().read_text())
    assert envelope["entry_count"] == 1000
    assert envelope["data"] == ARTICLES
