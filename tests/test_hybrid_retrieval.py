"""Hybrid retrieval should pass both kinds of selected evidence to the reader."""

import asyncio
import sys
import types
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

# As in test_litellm_client, skip the optional dataset imports in lib/__init__.py.
if "lib" not in sys.modules:
    _pkg = types.ModuleType("lib")
    _pkg.__path__ = [str(Path(__file__).parents[1] / "eval" / "lib")]
    sys.modules["lib"] = _pkg

from lib.llm import build_messages
from lib.retrieval import HybridRetriever, LocalAPIRetriever


@pytest.mark.parametrize("storage", ["local", "sharded", "inline"])
def test_hybrid_reader_receives_selected_images_and_passages(tmp_path, storage):
    tile = tmp_path / "shard_000" / "part" / "7.png.tiles" / "chunk_0000_00.png"
    hit = {"article_id": 7, "score": 0.9, "url": "https://example.org/image"}
    if storage == "inline":
        hit["image_base64"] = "YWFh" * 80
    else:
        tile.parent.mkdir(parents=True)
        tile.touch()
        if storage == "local":
            hit["path"] = str(tile)

    image = types.SimpleNamespace(
        get_hits=AsyncMock(return_value=[hit]), tiles_dir=str(tmp_path)
    )
    passages = [
        {"score": 0.95, "url": "https://example.org/text", "text": "Evidence"},
        {"score": 0.8, "text": "Below cutoff"},
    ]
    text = types.SimpleNamespace(get_hits=AsyncMock(return_value=passages))
    retriever = HybridRetriever(image, text, top_k=3, reader_top_k=2)
    result = asyncio.run(retriever.retrieve("Where?", {"id": "q"}))
    messages = build_messages("Where?", result, encode_image_fn=lambda path: "encoded")
    content = messages[-1]["content"]

    assert isinstance(content, list)
    assert [item["type"] for item in content] == ["text", "image_url"]
    assert content[0]["text"] == "Evidence\n\nQuestion: Where?"
    data = hit.get("image_base64", "encoded")
    assert content[1]["image_url"]["url"] == f"data:image/png;base64,{data}"
    assert result.image_urls == [hit["url"]]
    assert result.source_url == "https://example.org/text, https://example.org/image"


def test_direct_image_search_requests_inline_tiles(monkeypatch):
    # The image server omits the bytes unless asked, even for remote hits.
    response = types.SimpleNamespace(
        status=200, json=AsyncMock(return_value={"results": [{"hits": []}]})
    )
    post = MagicMock(return_value=nullcontext(response))
    aiohttp = types.SimpleNamespace(
        ClientSession=lambda: nullcontext(types.SimpleNamespace(post=post)),
        ClientTimeout=MagicMock(),
    )
    monkeypatch.setitem(sys.modules, "aiohttp", aiohttp)

    retriever = LocalAPIRetriever()
    asyncio.run(retriever.get_hits("Where?", {"id": "q"}))
    assert post.call_args.kwargs["json"]["include_images"] is True
