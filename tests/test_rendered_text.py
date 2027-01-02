"""Exercise --text-api --render-as-image without a model or a running server."""

import asyncio
import importlib
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import AsyncMock

import pytest
from PIL import Image, ImageChops


@pytest.fixture
def wrapper(monkeypatch, tmp_path):
    # Load the lightweight eval modules without importing the optional model clients.
    package = ModuleType("_eval_lib")
    package.__path__ = [str(Path(__file__).parents[1] / "eval" / "lib")]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    retrieval = importlib.import_module("_eval_lib.retrieval")
    yield retrieval.RenderedTextWrapper(AsyncMock(), render_dir=str(tmp_path))
    sys.modules.pop("_eval_lib.retrieval", None)
    sys.modules.pop("_eval_lib.pixel_query", None)


def test_render_as_image_returns_readable_pngs_in_score_order(wrapper):
    wrapper.base.get_hits.return_value = [
        {"text": "A retrieved passage.", "url": "https://example.org", "score": 0.9},
        {"text": "", "score": 0.8},
        {"text": "A second passage.", "url": "https://example.org", "score": 0.5},
    ]

    result = asyncio.run(wrapper.retrieve("question", {"id": "example"}))

    assert result.retrieval_type == "text_api+rendered"
    assert result.source_url == "https://example.org"
    assert [score for _, score in result.images] == [0.9, 0.5]
    assert result.images[0][0] != result.images[1][0]
    for path, _ in result.images:
        with Image.open(path) as image:
            assert image.format == "PNG"
            assert image.convert("L").getextrema() == (0, 255)


def test_render_cache_is_keyed_by_passage_and_omits_titles_and_urls(wrapper):
    hit = {"article_id": 42, "chunk_index": 2, "text": "original"}
    path = wrapper._render(hit)
    before = Path(path).stat().st_mtime_ns
    assert wrapper._render({**hit, "title": "answer", "url": "other"}) == path
    assert Path(path).stat().st_mtime_ns == before

    changed = wrapper._render({**hit, "text": "replacement"})
    assert changed != path
    assert Path(path).read_bytes() != Path(changed).read_bytes()


def test_long_unbroken_passage_wraps_inside_the_image(wrapper):
    path = wrapper._render({"text": "W" * 320})
    with Image.open(path) as image:
        ink = ImageChops.invert(image.convert("L")).getbbox()
        assert ink is not None
        left, top, right, bottom = ink
        assert 0 < left < right < image.width
        assert 0 < top < bottom < image.height
        assert bottom - top > 60


def test_failed_render_does_not_poison_the_cache(wrapper, monkeypatch, tmp_path):
    def interrupt(text, output_path):
        Path(output_path).write_bytes(b"incomplete")
        raise OSError("disk full")

    renderer = importlib.import_module("_eval_lib.pixel_query")
    with monkeypatch.context() as m:
        m.setattr(renderer, "render_text_chunk", interrupt)
        with pytest.raises(OSError, match="disk full"):
            wrapper._render({"text": "retry"})

    assert not list(tmp_path.iterdir())
    with Image.open(wrapper._render({"text": "retry"})) as image:
        image.verify()
