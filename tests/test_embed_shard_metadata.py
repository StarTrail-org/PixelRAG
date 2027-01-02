"""Saved shard paths and source hashes must round-trip through patch mode."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pixelrag_embed import embed


def _encode(tmp_path, items):
    encoded = []

    def encode(engine, prompt, images):
        encoded.extend(images)
        return [np.ones(4, dtype=np.float32) for _ in images]

    output = embed._embed_tile_infos_with_engine(
        None, 0, items, 2, str(tmp_path), encode, ""
    )
    return output, len(encoded)


@pytest.mark.parametrize("chunk", [True, False])
def test_unicode_shard_paths(tmp_path, chunk):
    path = tmp_path / "資料" / "page.png"
    path.parent.mkdir()
    Image.new("RGB", (64, 64)).save(path)
    item = (
        embed.ChunkInfo(0, 0, 0, str(path), 64, 64, 0, 64)
        if chunk
        else embed.TileInfo(0, 0, str(path), 64, 64, 64)
    )
    output, _ = _encode(tmp_path, [item])
    with np.load(output) as data:
        assert data["tile_paths"].tolist() == [str(path).encode()]
        assert data["image_hashes"].tolist() == [embed._hash_file(str(path)).encode()]


def test_paths_longer_than_512_bytes_are_not_truncated(tmp_path):
    path = tmp_path.joinpath(*(["folder" * 16] * 6), "page.png")
    path.parent.mkdir(parents=True)
    Image.new("RGB", (64, 64)).save(path)
    output, _ = _encode(tmp_path, [embed.TileInfo(0, 0, str(path), 64, 64, 64)])
    with np.load(output) as data:
        assert Path(data["tile_paths"][0].decode()) == path


def test_patch_compares_source_files_even_when_pixels_are_shared(tmp_path):
    directory = tmp_path / "1.png.tiles"
    directory.mkdir()
    names = ["first.png", "second.png"]
    image = Image.new("RGB", (64, 64), "red")
    for name, level in zip(names, (0, 9), strict=True):
        image.save(directory / name, compress_level=level)
    (directory / "tiles.json").write_text(
        json.dumps({"complete": True, "tiles": names})
    )
    items = embed.scan_shard_tiles(str(tmp_path))
    output, count = _encode(tmp_path, items)
    assert count == 1
    assert embed.diff_shard_hashes(output, str(tmp_path)) == ([], [], set())

    Image.new("RGB", (64, 64), "blue").save(directory / names[1])
    assert embed.diff_shard_hashes(output, str(tmp_path)) == ([items[1]], [], set())
