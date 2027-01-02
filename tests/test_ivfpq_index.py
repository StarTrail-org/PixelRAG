"""IVFPQ compression path for the FAISS index build (issue #153).

`build_ivf(pq_m>0)` must produce a trained, searchable IndexIVFPQ that keeps the
inner-product metric — `faiss.IndexIVFPQ` defaults to L2, which would silently
wreck ranking on these L2-normalized embeddings.
"""

import json
import sys

import numpy as np
import pytest

faiss = pytest.importorskip("faiss")
sys.path.insert(0, "embed/src")
from pixelrag_embed.index import build_ivf
from pixelrag_embed.index import test_search as run_search


def _write_shard(emb_dir, n=1024, dim=32):
    rng = np.random.default_rng(0)
    emb = rng.standard_normal((n, dim)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)  # L2-normalized (cosine/IP)
    np.savez(
        emb_dir / "shard_000.npz",
        embeddings=emb,
        article_ids=np.arange(n, dtype=np.int64),
        tile_indices=np.zeros(n, dtype=np.int32),
        chunk_indices=np.arange(n, dtype=np.int32),
        y_offsets=np.zeros(n, dtype=np.int32),
        tile_heights=np.full(n, 100, dtype=np.int32),
    )
    return emb


def test_ivfpq_index_is_built_trained_and_searchable(tmp_path):
    emb_dir = tmp_path / "emb"
    emb_dir.mkdir()
    emb = _write_shard(emb_dir, dim=32)
    out = tmp_path / "out"

    build_ivf(str(emb_dir), str(out), nlist=8, nprobe=8, pq_m=8, pq_nbits=4)

    index = faiss.read_index(str(out / "index.faiss"))
    assert isinstance(index, faiss.IndexIVFPQ)
    # The bug in the issue's own sketch: without the metric arg this would be L2.
    assert index.metric_type == faiss.METRIC_INNER_PRODUCT
    assert index.ntotal == emb.shape[0]
    _, ids = index.search(emb[:1], 5)
    assert ids.shape == (1, 5) and (ids[0] >= 0).all()

    summary = json.loads((out / "summary.json").read_text())
    assert summary["index_type"] == "ivfpq"
    assert summary["pq_m"] == 8 and summary["pq_nbits"] == 4


def test_pq_m_must_divide_dim(tmp_path):
    emb_dir = tmp_path / "emb"
    emb_dir.mkdir()
    _write_shard(emb_dir, dim=32)
    with pytest.raises(ValueError, match="divide"):
        build_ivf(str(emb_dir), str(tmp_path / "out"), nlist=8, pq_m=7)


def test_default_stays_ivfflat(tmp_path):
    emb_dir = tmp_path / "emb"
    emb_dir.mkdir()
    _write_shard(emb_dir, dim=32)
    out = tmp_path / "out"
    build_ivf(str(emb_dir), str(out), nlist=8)
    index = faiss.read_index(str(out / "index.faiss"))
    assert isinstance(index, faiss.IndexIVFFlat)


@pytest.mark.parametrize("pq_m", [0, 8])
def test_search_without_direct_map(tmp_path, capsys, pq_m):
    emb_dir = tmp_path / "emb"
    emb_dir.mkdir()
    _write_shard(emb_dir)
    out = tmp_path / "out"

    build_ivf(str(emb_dir), str(out), nlist=8, nprobe=8, pq_m=pq_m, pq_nbits=4)
    run_search(str(out), nprobe=8, k=3)

    stdout = capsys.readouterr().out
    assert "Top-3 results" in stdout
    assert "1. row=0," in stdout


@pytest.mark.parametrize("metric", ["ip", "l2"])
def test_flat_build_searches_all_rows_without_training(tmp_path, metric, capsys):
    src = tmp_path / "emb"
    src.mkdir()
    emb = _write_shard(src, n=3)
    out = tmp_path / "out"
    build_ivf(str(src), str(out), metric=metric, flat=True)
    index = faiss.read_index(str(out / "index.faiss"))
    assert isinstance(index, faiss.IndexFlat)
    assert index.metric_type == (
        faiss.METRIC_INNER_PRODUCT if metric == "ip" else faiss.METRIC_L2
    )
    scores, ids = index.search(emb, 3)
    expected = (
        emb @ emb.T if metric == "ip" else ((emb[:, None] - emb) ** 2).sum(axis=2)
    )
    np.testing.assert_allclose(
        scores, np.take_along_axis(expected, ids, axis=1), atol=1e-6
    )
    assert ids[:, 0].tolist() == [0, 1, 2]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["index_type"] == "flat"
    assert summary["nlist"] == summary["nprobe"] == 0
    run_search(str(out), k=10)
    output = capsys.readouterr().out
    assert "Training IVF" not in output
    assert output.count("article_id=") == 3


def test_flat_rejects_product_quantization_before_writing(tmp_path):
    with pytest.raises(ValueError, match="pq-m"):
        build_ivf(str(tmp_path), str(tmp_path / "out"), flat=True, pq_m=4)
    assert not (tmp_path / "out").exists()


def test_flat_build_command(tmp_path, monkeypatch):
    from pixelrag_index import pipelines
    from pixelrag_index.sources import Document

    doc = Document(id="a", url="https://example.com/a")
    tile_dir = tmp_path / "tiles" / "0.png.tiles"
    tile_dir.mkdir(parents=True)
    (tile_dir / "tiles.json").write_text(json.dumps({"url": doc.url, "tiles": []}))
    monkeypatch.setattr(pipelines, "make_source", lambda config: iter([doc]))
    commands = []
    monkeypatch.setattr(
        pipelines.subprocess, "run", lambda cmd, check: commands.append(cmd)
    )
    pipelines.build(
        {"source": {"type": "web"}, "output": str(tmp_path), "index": {"flat": True}}
    )
    assert "pixelrag_embed.index" in commands[-1]
    assert "--flat" in commands[-1]
    assert "--nlist" not in commands[-1]


@pytest.mark.parametrize(
    "override, error",
    [
        ({"backend": "qdrant"}, ValueError),
        ({"pq_m": 4}, ValueError),
        ({"flat": "false"}, TypeError),
    ],
)
def test_flat_validation_happens_before_ingest(override, error):
    from pixelrag_index import pipelines

    with pytest.raises(error, match="index.flat"):
        pipelines.build({"index": {"flat": True, **override}})
