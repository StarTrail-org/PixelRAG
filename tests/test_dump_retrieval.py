import asyncio
import base64
import json
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest

dump_retrieval = run_path(
    str(Path(__file__).parents[1] / "eval" / "lib" / "dump_retrieval.py")
)["dump_retrieval"]


def dump(directory, example_id, url, image, article_id=0):
    hit = {
        "article_id": article_id,
        "url": url,
        "path": "0.png.tiles/tile_0000.png",
        "image_base64": base64.b64encode(image).decode() if image else None,
    }

    async def prefetch(examples):
        retriever._cache = {ex["id"]: [hit] for ex in examples}

    retriever = SimpleNamespace(prefetch=prefetch, query_image_fn=None)
    args = SimpleNamespace(
        dump_retrieval=directory,
        task="simpleqa",
        local_api_url="",
        retrieval_top_k=1,
        nprobe=1,
    )
    examples = [{"id": example_id, "problem": "Which document?"}]
    asyncio.run(dump_retrieval(args, examples, retriever, {}))


@pytest.mark.parametrize(
    ("old_id", "new_image"), [(0, b"blue"), (0, None), ("0", b"blue")]
)
def test_resume_rejects_reassigned_article_id(tmp_path, old_id, new_image):
    dump(tmp_path, "first", "B.pdf", b"red", old_id)
    records = tmp_path / "records.jsonl"
    before = records.read_bytes()

    # Adding A.pdf before B.pdf in a rebuilt index reuses article 0.
    with pytest.raises(ValueError, match="article_id 0"):
        dump(tmp_path, "second", "A.pdf", new_image)

    assert records.read_bytes() == before
    assert (tmp_path / "tiles/0/tile_0000.png").read_bytes() == b"red"
    assert (tmp_path / "missing_tiles.jsonl").read_bytes() == b""


def test_resume_can_fill_a_missing_tile_for_the_same_document(tmp_path):
    dump(tmp_path, "first", "B.pdf", None)
    dump(tmp_path, "second", "B.pdf", b"red")
    rows = [
        json.loads(line)
        for line in (tmp_path / "records.jsonl").read_text().splitlines()
    ]
    assert [row["example_id"] for row in rows] == ["first", "second"]
    for row in rows:
        assert (tmp_path / row["retrieved_images"][0]["path"]).read_bytes() == b"red"


@pytest.fixture
def unrecorded_tile(tmp_path):
    # Interrupted after writing B.pdf's tile but before appending its record.
    tile = tmp_path / "tiles/0/tile_0000.png"
    tile.parent.mkdir(parents=True)
    tile.write_bytes(b"red")
    return tile


def test_resume_replaces_an_unrecorded_tile(tmp_path, unrecorded_tile):
    dump(tmp_path, "retry", "A.pdf", b"blue")
    assert unrecorded_tile.read_bytes() == b"blue"


def test_resume_rejects_an_unrecorded_tile_without_new_bytes(tmp_path, unrecorded_tile):
    # Even a missing hit would let pack_bench pick up B.pdf's image.
    with pytest.raises(ValueError, match="Unrecorded tile"):
        dump(tmp_path, "retry", "A.pdf", None)
    assert (tmp_path / "records.jsonl").read_bytes() == b""
    assert (tmp_path / "missing_tiles.jsonl").read_bytes() == b""
    assert unrecorded_tile.read_bytes() == b"red"


def test_resume_keeps_a_manually_filled_tile_without_a_url(tmp_path):
    dump(tmp_path, "first", None, None)
    tile = tmp_path / "tiles/0/tile_0000.png"
    tile.parent.mkdir(parents=True, exist_ok=True)
    tile.write_bytes(b"filled")

    dump(tmp_path, "second", "B.pdf", b"blue")
    assert tile.read_bytes() == b"filled"
