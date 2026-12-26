"""embed_shard must drop stored rows whose chunk is no longer on disk.

An incremental run reuses the shard's .npz and embeds only new or changed
chunks. It carried every other stored row forward, so a removed document stayed
in the index, and a document re-rendered with fewer chunks kept the old tail.
"""

import json
import os
import shutil

import numpy as np
import pytest
from pixelrag_embed import embed

DIM = 4


@pytest.fixture
def embedded(monkeypatch):
    """Replace the GPU worker; returns the chunk names it was asked to embed."""
    calls = []

    def gpu_worker(gpu_id, infos, model, batch_size, result_dir, backend, **kwargs):
        calls.append(sorted(f"{i.article_id}/{i.chunk_index}" for i in infos))
        n = len(infos)
        path = os.path.join(result_dir, f"partial_gpu{gpu_id}.npz")
        np.savez(
            path,
            embeddings=np.full((n, DIM), len(calls), dtype=np.float16),
            article_ids=np.array([i.article_id for i in infos], dtype=np.int64),
            tile_indices=np.array([i.tile_index for i in infos], dtype=np.int32),
            chunk_indices=np.array([i.chunk_index for i in infos], dtype=np.int32),
            page_heights=np.zeros(n, dtype=np.int32),
            viewport_widths=np.zeros(n, dtype=np.int32),
            tile_heights=np.zeros(n, dtype=np.int32),
            image_hashes=np.full(n, b"", dtype="S32"),
            tile_paths=np.array([i.chunk_path for i in infos], dtype="S512"),
            y_offsets=np.zeros(n, dtype=np.int32),
        )
        return path

    monkeypatch.setattr(embed, "gpu_worker", gpu_worker)
    return calls


def _write_article(tiles, article_id, n_chunks, mtime=None):
    article = tiles / f"{article_id}.png.tiles"
    shutil.rmtree(article, ignore_errors=True)
    article.mkdir(parents=True)
    chunks = []
    for i in range(n_chunks):
        name = f"chunk_0000_{i:02d}.png"
        (article / name).write_bytes(b"png")
        if mtime is not None:
            os.utime(article / name, (mtime, mtime))
        chunks.append(
            {
                "file": name,
                "tile_index": 0,
                "chunk_index": i,
                "y_offset": 0,
                "height": 32,
            }
        )
    (article / "chunks.json").write_text(
        json.dumps({"article_id": article_id, "chunks": chunks})
    )


def _embed(tmp_path, tiles="tiles", **kwargs):
    result = embed.embed_shard(
        str(tmp_path / tiles), str(tmp_path / "out"), gpu_ids=[0], **kwargs
    )
    with np.load(result["output_path"]) as npz:
        rows = zip(npz["article_ids"].tolist(), npz["chunk_indices"].tolist())
        return {f"{a}/{c}": int(e[0]) for (a, c), e in zip(rows, npz["embeddings"])}


def test_removed_article_is_dropped_without_embedding_anything(tmp_path, embedded):
    tiles = tmp_path / "tiles"
    _write_article(tiles, 0, 1, mtime=1)
    _write_article(tiles, 1, 2, mtime=1)
    assert _embed(tmp_path) == {"0/0": 1, "1/0": 1, "1/1": 1}

    shutil.rmtree(tiles / "1.png.tiles")
    assert _embed(tmp_path) == {"0/0": 1}
    assert len(embedded) == 1


def test_article_with_fewer_chunks_loses_the_old_tail(tmp_path, embedded):
    tiles = tmp_path / "tiles"
    _write_article(tiles, 0, 1, mtime=1)
    _write_article(tiles, 1, 3, mtime=1)
    _embed(tmp_path)

    # Position 1 now holds a shorter document, rendered after the .npz.
    _write_article(tiles, 1, 1, mtime=2**33)
    assert _embed(tmp_path) == {"0/0": 1, "1/0": 2}
    assert embedded[-1] == ["1/0"]


def test_skipped_articles_keep_their_rows(tmp_path, embedded):
    # --resume passes already-embedded ids, which are left out of the scan. Their
    # rows stay even when the chunks were deleted after embedding.
    tiles = tmp_path / "tiles"
    _write_article(tiles, 0, 1, mtime=1)
    _write_article(tiles, 1, 1, mtime=1)
    _embed(tmp_path)

    shutil.rmtree(tiles / "1.png.tiles")
    _write_article(tiles, 2, 1, mtime=1)
    assert _embed(tmp_path, skip_article_ids={0, 1}) == {"0/0": 1, "1/0": 1, "2/0": 2}


def test_second_directory_keeps_the_rows_of_the_first(tmp_path, embedded):
    # A directory name without a shard number maps to shard_000, so both runs
    # write the same .npz. The first directory's chunks are still on disk.
    _write_article(tmp_path / "wiki", 0, 2, mtime=1)
    _write_article(tmp_path / "news", 1, 1, mtime=1)
    _embed(tmp_path, "wiki")
    assert _embed(tmp_path, "news") == {"0/0": 1, "0/1": 1, "1/0": 2}


def test_unreadable_manifest_does_not_discard_rows(tmp_path, embedded):
    # The scan skips the article, but its chunks have not been removed.
    tiles = tmp_path / "tiles"
    _write_article(tiles, 0, 1, mtime=1)
    _write_article(tiles, 1, 1, mtime=1)
    _embed(tmp_path)

    (tiles / "0.png.tiles" / "chunks.json").write_text("{")
    assert _embed(tmp_path) == {"0/0": 1, "1/0": 1}
    assert len(embedded) == 1


def test_full_tile_mode_keeps_every_row_of_a_tile(tmp_path, embedded):
    # One tile is stored as one row per strip, but scanned as a single tile.
    article = tmp_path / "tiles" / "0.png.tiles"
    article.mkdir(parents=True)
    (article / "tile_0000.png").write_bytes(b"png")
    os.utime(article / "tile_0000.png", (1, 1))
    (article / "tiles.json").write_text(
        json.dumps({"article_id": 0, "tiles": ["tile_0000.png"], "complete": True})
    )
    (tmp_path / "out").mkdir()
    np.savez(
        tmp_path / "out" / "shard_000.npz",
        embeddings=np.ones((2, DIM), dtype=np.float16),
        article_ids=np.array([0, 0]),
        tile_indices=np.array([0, 0]),
        chunk_indices=np.array([0, 1]),
    )
    assert _embed(tmp_path, mode="tiles") == {"0/0": 1, "0/1": 1}
    assert embedded == []


def test_incremental_build_requires_matching_width(tmp_path, embedded):
    _write_article(tmp_path / "tiles", 0, 1, mtime=1)
    _embed(tmp_path, max_chunk_width=1400)
    _embed(tmp_path, max_chunk_width=1400)
    assert len(embedded) == 1
    with pytest.raises(ValueError, match="1400"):
        _embed(tmp_path)
    assert len(embedded) == 1


def test_legacy_shard_uses_default_width(tmp_path, embedded):
    _write_article(tmp_path / "tiles", 0, 1, mtime=1)
    _embed(tmp_path)
    _embed(tmp_path, max_chunk_width=875)
    assert len(embedded) == 1
    with pytest.raises(ValueError, match="875"):
        _embed(tmp_path, max_chunk_width=1400)


def test_chunk_width_is_a_cap_after_patch_alignment():
    from PIL import Image

    image = Image.new("RGB", (2100, 1050))
    assert embed._clamp_width_pil(image).size == (868, 448)
    assert embed._clamp_width_pil(image, 1399).size == (1372, 672)
    assert embed._clamp_width_pil(image, 2200) is image
    assert embed._clamp_width_pil(image, 55).size == (28, 28)
    with pytest.raises(ValueError, match="width"):
        embed._clamp_width_pil(image, 27)


def test_gpu_pipeline_resizes_before_embedding(tmp_path):
    from PIL import Image

    path = tmp_path / "page.png"
    Image.new("RGB", (2100, 1050)).save(path)
    tile = embed.TileInfo(0, 0, str(path), 1050, 2100, 1050)
    sizes = []

    def encode(engine, prompt, images):
        sizes.extend(img.size for img in images)
        return [np.ones(DIM, dtype=np.float32) for _ in images]

    embed._embed_tile_infos_with_engine(
        None, 0, [tile], 1, str(tmp_path), encode, "", max_chunk_width=1400
    )
    assert sizes == [(1400, 700)]
