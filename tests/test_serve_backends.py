"""VectorBackend contract tests: FAISS and Qdrant must behave identically.

Both backends are exercised against the same tiny synthetic corpus: 12
vectors across 4 articles, two departments. The suite verifies the shared
raw_search contract — hit shape, ranking, the article_ids pre-filter (the
department feature), min_tile_height handling, and reconstruct(). FAISS runs
twice, flat and IVF: `raw_search` takes a different filter path for an IndexIVF
(`SearchParametersIVF`) than for a flat index, and production indexes are IVF.

These run only when the heavy optional deps are installed (`[serve]` /
`[qdrant]` extras); CI's core-only install skips them. Qdrant runs fully
in-process via QdrantClient(":memory:") — no server needed.
"""

import json
from unittest.mock import patch

import numpy as np
import pytest

faiss = pytest.importorskip("faiss", reason="serve extra not installed")

from pixelrag_serve.backends import FaissBackend

DIM = 8
N_VECTORS = 12
NLIST = 2  # IVF lists for the ivf_faiss_backend fixture
# vector i belongs to article i // 3 (articles 0..3); departments: 0,1 -> "eng", 2,3 -> "hr"
ARTICLE_OF = [i // 3 for i in range(N_VECTORS)]
ENG_ARTICLES = np.asarray([0, 1])
HR_ARTICLES = np.asarray([2, 3])


def _unit(v):
    return v / np.linalg.norm(v)


def _make_vectors():
    rng = np.random.default_rng(42)
    return np.stack([_unit(rng.normal(size=DIM)) for _ in range(N_VECTORS)]).astype(
        "float32"
    )


VECTORS = _make_vectors()


def _faiss_backend_for(index, index_dir):
    """Write the on-disk layout FaissBackend expects and open it."""
    faiss.write_index(index, str(index_dir / "index.faiss"))
    np.savez(
        index_dir / "metadata.npz",
        article_ids=np.asarray(ARTICLE_OF),
        tile_indices=np.zeros(N_VECTORS, dtype=np.int64),
        chunk_indices=np.arange(N_VECTORS) % 3,
        y_offsets=np.zeros(N_VECTORS, dtype=np.int64),
        tile_heights=np.full(N_VECTORS, 100 + 10 * np.arange(N_VECTORS) % 200),
    )
    (index_dir / "summary.json").write_text(json.dumps({"backend": "faiss"}))
    return FaissBackend(str(index_dir), {"dimension": DIM})


@pytest.fixture(scope="module")
def faiss_backend(tmp_path_factory):
    index = faiss.IndexFlatIP(DIM)
    index.add(VECTORS)
    return _faiss_backend_for(index, tmp_path_factory.mktemp("faiss_index"))


@pytest.fixture(scope="module")
def ivf_faiss_backend(tmp_path_factory):
    """IVF index: production shape, and a different filter path.

    `raw_search` builds `SearchParametersIVF(sel=..., nprobe=...)` for an
    IndexIVF and plain `SearchParameters` otherwise, so a flat index alone
    never exercises the branch real deployments run. nprobe = nlist keeps
    results exact, so the shared contract assertions still hold.
    """
    quantizer = faiss.IndexFlatIP(DIM)
    index = faiss.IndexIVFFlat(quantizer, DIM, NLIST, faiss.METRIC_INNER_PRODUCT)
    index.train(VECTORS)
    index.add(VECTORS)
    index.nprobe = NLIST
    return _faiss_backend_for(index, tmp_path_factory.mktemp("ivf_index"))


@pytest.fixture(scope="module")
def qdrant_backend():
    pytest.importorskip("qdrant_client", reason="qdrant extra not installed")
    from pixelrag_serve.backends import QdrantBackend
    from qdrant_client import QdrantClient, models

    client = QdrantClient(":memory:")
    client.create_collection(
        "pixelrag",
        vectors_config=models.VectorParams(size=DIM, distance=models.Distance.DOT),
    )
    client.upsert(
        "pixelrag",
        points=[
            models.PointStruct(
                id=i,
                vector=VECTORS[i].tolist(),
                payload={
                    "article_id": ARTICLE_OF[i],
                    "tile_index": 0,
                    "chunk_index": i % 3,
                    "y_offset": 0,
                    "tile_height": int(100 + 10 * i % 200),
                },
            )
            for i in range(N_VECTORS)
        ],
    )
    backend = QdrantBackend.__new__(QdrantBackend)
    backend.collection = "pixelrag"
    backend.client = client
    backend.dimension = DIM
    return backend


def _backends(request):
    return request.getfixturevalue(request.param)


@pytest.fixture(params=["faiss_backend", "ivf_faiss_backend", "qdrant_backend"])
def backend(request):
    return _backends(request)


def test_raw_search_hit_shape_and_ranking(backend):
    query = VECTORS[4:5]  # exact vector -> must be its own top hit
    (hits,) = backend.raw_search(query, 3)
    assert len(hits) == 3
    top = hits[0]
    assert int(top["vector_id"]) == 4
    assert top["article_id"] == ARTICLE_OF[4]
    assert set(top) >= {
        "score",
        "vector_id",
        "article_id",
        "tile_index",
        "chunk_index",
        "y_offset",
        "tile_height",
    }
    assert hits[0]["score"] >= hits[1]["score"] >= hits[2]["score"]


def test_article_ids_prefilter_restricts_results(backend):
    # Query WITH an eng vector but filter to hr articles: every hit must be hr.
    query = VECTORS[0:1]
    (hits,) = backend.raw_search(query, 6, article_ids=HR_ARTICLES)
    assert hits, "filtered search must still return results"
    assert all(h["article_id"] in (2, 3) for h in hits)
    # And the unfiltered search does find the eng vector first (sanity).
    (unfiltered,) = backend.raw_search(query, 3)
    assert int(unfiltered[0]["vector_id"]) == 0


def test_prefilter_guarantees_k_within_department(backend):
    # hr has 6 vectors; asking for 6 filtered hits must return all 6 —
    # the point of pre-filtering over post-filtering.
    (hits,) = backend.raw_search(VECTORS[6:7], 6, article_ids=HR_ARTICLES)
    assert len(hits) == 6
    assert sorted(int(h["vector_id"]) for h in hits) == [6, 7, 8, 9, 10, 11]


def test_prefilter_reaches_lists_outside_nprobe(tmp_path):
    # One IVF list per department, one list probed. The ivf fixture probes every
    # list, so it cannot show a filter that only sees the lists near the query.
    centroids = np.eye(2, DIM, dtype="float32")
    vectors = centroids.repeat(6, axis=0)
    vectors[:, 2] = np.linspace(0.6, 0.1, N_VECTORS)  # distinct scores
    faiss.normalize_L2(vectors)
    quantizer = faiss.IndexFlatIP(DIM)
    quantizer.add(centroids)
    index = faiss.IndexIVFFlat(quantizer, DIM, 2, faiss.METRIC_INNER_PRODUCT)
    index.train(vectors)
    index.add(vectors)
    index.nprobe = 1
    backend = _faiss_backend_for(index, tmp_path)
    query = vectors[0:1]  # an eng vector

    (hits,) = backend.raw_search(query, 6, article_ids=HR_ARTICLES)
    assert [h["vector_id"] for h in hits] == [6, 7, 8, 9, 10, 11]
    # Without a filter, nprobe still decides how many lists are searched.
    (unfiltered,) = backend.raw_search(query, N_VECTORS)
    assert {h["article_id"] for h in unfiltered} == set(ENG_ARTICLES)


def test_filter_cache_key_reuses_positions(faiss_backend):
    (first,) = faiss_backend.raw_search(
        VECTORS[0:1], 3, article_ids=ENG_ARTICLES, filter_cache_key="dept:eng"
    )
    assert "dept:eng" in faiss_backend._filter_positions
    cached = faiss_backend._filter_positions["dept:eng"]
    (second,) = faiss_backend.raw_search(
        VECTORS[0:1], 3, article_ids=ENG_ARTICLES, filter_cache_key="dept:eng"
    )
    assert faiss_backend._filter_positions["dept:eng"] is cached
    assert [h["vector_id"] for h in first] == [h["vector_id"] for h in second]


def test_reconstruct_round_trips(backend):
    vecs = backend.reconstruct([1, 5])
    assert len(vecs) == 2
    np.testing.assert_allclose(np.asarray(vecs[0]), VECTORS[1], atol=1e-6)
    np.testing.assert_allclose(np.asarray(vecs[1]), VECTORS[5], atol=1e-6)


def test_reconstruct_unknown_id_is_none(backend):
    # Both backends report an id they don't hold as None rather than raising —
    # /reconstruct is public, so an unknown id must not become a 500.
    assert backend.reconstruct([1, 10**6])[1:] == [None]


def test_reconstruct_non_integer_id_is_none(faiss_backend):
    # FAISS ids are integers; a non-numeric id is a client mistake, not a crash.
    assert faiss_backend.reconstruct(["not-an-id"]) == [None]


def test_qdrant_reconstruct_keeps_valid_ids_in_a_mixed_batch(qdrant_backend):
    # In-memory Qdrant skips malformed IDs, but the server rejects the entire
    # request. Check what actually crosses the client boundary.
    client = qdrant_backend.client
    uid = "c19c9db1-2183-4698-8f4d-4e6c14c71acc"
    with patch.object(client, "retrieve", wraps=client.retrieve) as retrieve:
        rows = qdrant_backend.reconstruct([0, "missing", 1, -1, uid.upper(), 2**64, 0])
    assert set(retrieve.call_args.kwargs["ids"]) == {0, 1, uid}
    assert rows[1] is None
    assert rows[3:6] == [None, None, None]
    np.testing.assert_allclose(
        [rows[0], rows[2], rows[6]], VECTORS[[0, 1, 0]], atol=1e-6
    )


def test_qdrant_reconstruct_skips_an_entirely_invalid_batch(qdrant_backend):
    with patch.object(qdrant_backend.client, "retrieve") as retrieve:
        assert qdrant_backend.reconstruct(["missing", -1]) == [None, None]
    retrieve.assert_not_called()


def test_k_zero_returns_empty(backend):
    assert backend.raw_search(VECTORS[0:1], 0) == [[]]
