#!/usr/bin/env python3
"""FAISS-based visual search API.

Serves a FAISS index over visual embeddings (Wikipedia screenshots, news images, or any pre-built index).
Supports text and image queries (single or batch) via Qwen3-VL-Embedding-2B.

Embedding backend: direct transformers-based inference (SDPA attention).
Produces embeddings aligned with indexes built via the direct_gpu pipeline (cosine = 1.0).

Usage:
    # Start server (CPU, default)
    pixelrag-serve \
        --index-dir ./index \
        --tiles-dir ./tiles \
        --articles-json ./articles.json \
        --model Qwen/Qwen3-VL-Embedding-2B \
        --port 30001

    # Start server (CUDA)
    pixelrag-serve \
        --index-dir ./index \
        --tiles-dir ./tiles \
        --articles-json ./articles.json \
        --model Qwen/Qwen3-VL-Embedding-2B \
        --device cuda \
        --port 30001

    # Search
    curl -X POST http://localhost:30001/search \
        -H "Content-Type: application/json" \
        -d '{"queries": [{"text": "Nikola Tesla"}], "n_docs": 10}'
"""

import argparse
import asyncio
import base64
import contextvars
import functools
import io
import json
import logging
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from PIL import Image
from pydantic import BaseModel, Field

_request_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id",
    default="-",
)
"""Per-request tracing ID, propagated across async context switches."""


def _sanitize_request_id(raw: str) -> str | None:
    """Return *raw* if it looks safe (≤64 chars, alphanumeric + ``-_``), else None."""
    if len(raw) > 64:
        return None
    if raw.replace("-", "").replace("_", "").isalnum():
        return raw.strip()
    return None


class _RequestIDFilter(logging.Filter):
    """Logging filter that injects the current request ID into every record.

    Registered on the root logger so that third-party loggers (uvicorn,
    httpx, …) also see a ``[-]`` placeholder instead of crashing on
    ``%(req)s`` in the format string.
    """

    def filter(self, record):
        record.req = _request_id_ctx.get()
        return True


logger = logging.getLogger("search_api")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: [%(req)s] %(message)s",
)
for handler in logging.getLogger().handlers:
    handler.addFilter(_RequestIDFilter())

_query_log_lock = threading.Lock()
_query_log_path: Path | None = None


def _init_query_log():
    global _query_log_path
    log_dir = Path(os.environ.get("PIXELRAG_QUERY_LOG_DIR", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    _query_log_path = log_dir / "queries.jsonl"


def _log_query(req: "SearchRequest", request_id: str, source: str | None = None):
    if _query_log_path is None:
        return
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "source": source,
        "queries": [q.text for q in req.queries],
        "has_image": [q.image is not None for q in req.queries],
        "n_docs": req.n_docs,
        "department": req.department,
    }
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _query_log_lock:
        with open(_query_log_path, "a") as f:
            f.write(line)


app = FastAPI(title="PixelRAG Search API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _request_id_middleware(request: Request, call_next):
    """Inject a per-request tracing ID into logs and the response header.

    Reads ``X-Request-ID`` from the incoming request (sanitised), or
    generates a fresh 16-hex-char ID.  The ID is stored in a
    :class:`contextvars.ContextVar` so it flows through ``await``
    boundaries and is picked up by :class:`_RequestIDFilter`.
    The *response* always carries ``X-Request-ID`` so callers can
    correlate client-side and server-side traces.
    """
    incoming = request.headers.get("X-Request-ID")
    # A malformed incoming ID sanitises to None — fall back to a fresh ID
    # rather than letting None reach the ContextVar / response header.
    req_id = (incoming and _sanitize_request_id(incoming)) or uuid.uuid4().hex[:16]
    token = _request_id_ctx.set(req_id)
    try:
        response: Response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response
    finally:
        _request_id_ctx.reset(token)


# Global state loaded at startup
_state = {}


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class Query(BaseModel):
    text: str | None = None
    image: str | None = None  # base64-encoded image
    embedding: list[float] | None = None  # pre-computed query embedding


class SearchRequest(BaseModel):
    # Bounded: an unbounded batch multiplies every per-query cost (embedding,
    # image decode) on the public endpoint. Real callers send 1; 32 is generous.
    queries: list[Query] = Field(max_length=32)
    # Bounded: fetch_k = n_docs * 10 feeds FAISS search k, so an unbounded value
    # is a trivial OOM/DoS on the public endpoint. Largest real caller uses 10.
    n_docs: int = Field(default=10, ge=1, le=1000)
    # Override the default nprobe. FAISS can't search with 0 or store a
    # negative value (both were 500s); values above nlist are clamped by FAISS,
    # so there is no upper bound here.
    nprobe: int | None = Field(default=None, ge=1)
    min_tile_height: int | None = None  # filter out small/blank chunks
    # Override the query embedding instruction. Bounded: it is embedded with
    # every query in the batch.
    instruction: str | None = Field(default=None, max_length=512)
    include_images: bool = False  # return base64-encoded tile images
    articles_only: bool = False  # drop Wikipedia meta pages (Portal:, List_of_, …)
    # Restrict search to one department (articles.json "department" field, set by
    # `pixelrag index build` from the source directory layout). Pre-filters inside
    # FAISS via an IDSelector — not a post-filter, so n_docs results are guaranteed
    # when the department has enough tiles.
    department: str | None = None
    hybrid: bool = False  # enable hybrid text+visual search (RRF fusion with BM25)


# Wikipedia meta/aggregator pages that pollute "find the article" results.
# Matches both bare titles ("Portal:The_arts/Featured_picture",
# "List_of_German_physicists") and full /wiki/ URLs. Opt-in via articles_only.
_META_RE = re.compile(
    r"(?:^|/wiki/)(?:Portal|Wikipedia|WP|Template|Category|Draft|Help|File|Module|Book|Special|Talk|MediaWiki|Topic)[ _]*:"
    r"|(?:^|/wiki/)(?:List|Outline|Index|Glossary|Timeline)[ _]of[ _]"
    r"|\(disambiguation\)"
    r"|[ _]\((?:surname|given[ _]name)\)",
    re.IGNORECASE,
)


def _is_meta(url: str) -> bool:
    return bool(_META_RE.search(url))


def _department_article_ids(department: str) -> np.ndarray:
    """Article ids belonging to a department (articles.json "department" field).

    Backend-agnostic: the ids are handed to VectorBackend.raw_search, which
    turns them into its native pre-filter (FAISS: IDSelector over vector rows;
    Qdrant: payload filter on article_id).
    """
    dept_to_aids = _state.get("dept_to_aids") or {}
    if not dept_to_aids:
        raise HTTPException(
            status_code=400,
            detail="Index was built without department metadata; rebuild with "
            "`pixelrag index build` from a directory-per-department source.",
        )
    aids = dept_to_aids.get(department)
    if aids is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown department {department!r}. "
            f"Available: {sorted(dept_to_aids)}",
        )
    return aids


class Hit(BaseModel):
    score: float
    vector_id: int | str
    article_id: int
    tile_index: int
    chunk_index: int
    y_offset: int
    tile_height: int
    path: str
    url: str
    # Which (tile, chunk) coordinates actually exist on disk for this article,
    # e.g. "0:0-8,1:0-4" — lets agents page through an article without
    # guessing coordinates past its end.
    article_pages: str | None = None
    image_base64: str | None = None


class QueryResult(BaseModel):
    hits: list[Hit]


class SearchResponse(BaseModel):
    results: list[QueryResult]


class StatusResponse(BaseModel):
    total_vectors: int
    dimension: int
    nlist: int
    nprobe: int
    model: str
    index_dir: str = ""
    tiles_dir: str = ""
    index_built_at: str
    index_size_bytes: int
    metadata_size_bytes: int


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

DEFAULT_INSTRUCTION = "Retrieve images or text relevant to the user's query."

# Bounds for attacker-controlled query images on the public /search endpoint.
# ~10 MB of base64 caps the payload/decode; 25 MP caps the decoded RGB canvas
# (query images are downscaled far below this for the VL model anyway).
_MAX_IMAGE_B64_LEN = 10 * 1024 * 1024
_MAX_IMAGE_PIXELS = 25_000_000

# Most on-demand renders one /search request may trigger (see the search handler).
# A real caller asks for n_docs=10 with include_images, so this is generous.
_MAX_ONDEMAND_RENDERS = 16


def _parse_queries(
    queries: list[Query], instruction: str | None = None
) -> tuple[list[dict], list[Image.Image | None]]:
    """Parse queries into chat messages and optional images."""
    instr = DEFAULT_INSTRUCTION if instruction is None else instruction
    messages_list = []
    images = []
    for q in queries:
        # Build chat messages for apply_chat_template
        sys_content = [{"type": "text", "text": instr}]
        user_content = []
        img = None
        if q.image:
            # Accept both a raw base64 string and a data URL
            # ("data:image/png;base64,...") — strip the prefix if present,
            # otherwise b64decode chokes on it ("Incorrect padding").
            img_data = q.image
            if img_data.startswith("data:"):
                img_data = img_data.split(",", 1)[-1]
            # Public endpoint: q.image is attacker-controlled. Bound the payload
            # and the decoded canvas so an oversized blob or a tiny
            # "decompression bomb" can't OOM the service, and turn any decode
            # failure into a clean 400 instead of an uncaught 500.
            if len(img_data) > _MAX_IMAGE_B64_LEN:
                raise HTTPException(
                    status_code=400,
                    detail=f"image too large (max {_MAX_IMAGE_B64_LEN} base64 chars)",
                )
            try:
                img = Image.open(io.BytesIO(base64.b64decode(img_data)))
                if img.width * img.height > _MAX_IMAGE_PIXELS:
                    raise HTTPException(
                        status_code=400,
                        detail=f"image too large (max {_MAX_IMAGE_PIXELS} pixels)",
                    )
                img = img.convert("RGB")
            except HTTPException:
                raise
            except Exception:
                raise HTTPException(status_code=400, detail="invalid image data")
            user_content.append({"type": "image", "image": img})
        if q.text:
            user_content.append({"type": "text", "text": q.text})
        if not user_content:
            raise HTTPException(
                status_code=400, detail="Query must have text, image, or both"
            )
        messages_list.append(
            [
                {"role": "system", "content": sys_content},
                {"role": "user", "content": user_content},
            ]
        )
        images.append(img)
    return messages_list, images


def _encode_queries(queries: list[Query], instruction: str | None = None) -> np.ndarray:
    """Encode queries via HF transformers + SDPA (~42ms/query on GPU, exact index alignment).

    Uses the same model + attention backend (SDPA) as the index-building pipeline
    (embed_tiles.py direct_gpu backend), so embeddings are identical (cosine = 1.0).
    """
    import torch

    model = _state["model"]
    processor = _state["processor"]
    device = _state["device"]
    messages_list, images = _parse_queries(queries, instruction)

    texts = [
        processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        for msgs in messages_list
    ]
    # Separate image and non-image inputs for the processor
    img_list = [img for img in images if img is not None]
    if img_list:
        inputs = processor(
            text=texts, images=img_list, return_tensors="pt", padding=True
        )
    else:
        inputs = processor(text=texts, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.model(**inputs)

    # Last-token pooling + L2 normalize — use last_hidden_state (post-RMSNorm)
    last_hidden = outputs.last_hidden_state
    attention_mask = inputs["attention_mask"]
    last_token_indices = attention_mask.sum(dim=1) - 1
    pooled = last_hidden[
        torch.arange(last_hidden.size(0), device=last_hidden.device),
        last_token_indices,
    ]
    pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
    return pooled.cpu().float().numpy()


def _normalize_query_embeddings(queries: list[Query]) -> np.ndarray:
    """Normalize externally supplied query embeddings to match service behavior."""
    if not queries:
        return np.zeros((0, _state["dimension"]), dtype=np.float32)
    if any(q.embedding is None for q in queries):
        raise HTTPException(
            status_code=400,
            detail="When using pre-computed embeddings, every query must provide `embedding`.",
        )
    if any(q.text is not None or q.image is not None for q in queries):
        raise HTTPException(
            status_code=400,
            detail="Pre-computed embeddings cannot be mixed with text/image fields in the same request.",
        )

    # Reject ragged input as 400 before NumPy raises an uncaught error (500).
    expected_dim = _state["dimension"]
    for query in queries:
        actual_dim = len(query.embedding)
        if actual_dim != expected_dim:
            raise HTTPException(
                status_code=400,
                detail=f"Embedding dim mismatch: got {actual_dim}, expected {expected_dim}.",
            )

    embeddings = np.asarray([q.embedding for q in queries], dtype=np.float32)
    if embeddings.ndim != 2:
        raise HTTPException(
            status_code=400, detail="Embeddings must have shape [batch, dim]."
        )

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, 1e-12)
    return embeddings


# ---------------------------------------------------------------------------
# Path / URL resolution
# ---------------------------------------------------------------------------


def _article_tiles_dir(article_id: int) -> tuple[str, bool] | None:
    """Find an article's tile directory and whether it uses the flat layout."""
    tiles_dir = _state["tiles_dir"]
    tiles_dirname = f"{article_id}.png.tiles"
    flat_dir = os.path.join(tiles_dir, tiles_dirname)
    if os.path.isdir(flat_dir):
        return flat_dir, True

    shard_size = _state.get("shard_size", 8284)
    top_shard = article_id // shard_size
    top_shard_dir = os.path.join(tiles_dir, f"shard_{top_shard:03d}")
    if os.path.isdir(top_shard_dir):
        for sub in sorted(os.listdir(top_shard_dir)):
            sub_path = os.path.join(top_shard_dir, sub, tiles_dirname)
            if os.path.isdir(sub_path):
                return sub_path, False
    return None


def _resolve_path(article_id: int, tile_index: int, chunk_index: int) -> str:
    """Resolve a materialized chunk path (on-demand cache is handled separately)."""
    tiles_dir = _state["tiles_dir"]
    chunk_name = f"chunk_{tile_index:04d}_{chunk_index:02d}.png"
    article_location = _article_tiles_dir(article_id)

    if article_location is not None:
        article_dir, is_flat = article_location
        chunk_path = os.path.join(article_dir, chunk_name)
        if os.path.exists(chunk_path):
            return chunk_path

        # PDF page fallback is supported only in the flat layout.
        if is_flat:
            page_path = os.path.join(article_dir, f"tile_{tile_index:04d}.jpg")
            if os.path.exists(page_path):
                return page_path

        # Sharded chunks may be served as padded/raw files by the caller.
        if not is_flat:
            return chunk_path

    # Fallback: shard path without checking existence (serve may run without tiles)
    shard_size = _state.get("shard_size", 8284)
    top_shard = article_id // shard_size
    return os.path.join(
        tiles_dir,
        f"shard_{top_shard:03d}",
        "?",
        f"{article_id}.png.tiles",
        chunk_name,
    )


@functools.lru_cache(maxsize=8192)
def _article_pages(article_id: int) -> str | None:
    """Map of materialized article images: "0:0-8,1:0-4".

    Lets clients (notably the chat agent) page through an article without
    probing nonexistent coordinates. Returns None in on-demand mode (even
    for cached images) or when the article dir can't be found.
    Flat-layout PDF page JPEGs are exposed at chunk 0, unless that page has
    materialized chunks, whose range takes precedence. Source page indices
    are retained, including gaps in a selected PDF page set.
    """
    if _state.get("ondemand") is not None:
        return None
    article_location = _article_tiles_dir(article_id)
    if article_location is None:
        return None
    d, is_flat = article_location
    tiles: dict[int, list[int]] = {}
    pages: set[int] = set()
    for name in os.listdir(d):
        m = re.match(r"chunk_(\d{4})_(\d{2})\.(?:png|jpg|jpeg)$", name)
        if m:
            tiles.setdefault(int(m.group(1)), []).append(int(m.group(2)))
        elif is_flat:
            # Match the PDF fallback supported by _resolve_path. Do not
            # advertise sharded page files that the tile endpoint cannot serve.
            m = re.match(r"tile_(\d{4})\.jpg$", name)
            if m and os.path.isfile(os.path.join(d, name)):
                pages.add(int(m.group(1)))
    for page in pages:
        tiles.setdefault(page, [0])
    if not tiles:
        return None
    return ",".join(f"{t}:{min(cs)}-{max(cs)}" for t, cs in sorted(tiles.items()))


def _resolve_url(article_id: int) -> str:
    """Resolve URL or title from article_id."""
    articles = _state["articles"]
    if article_id < len(articles):
        entry = articles[article_id]
        if isinstance(entry, dict):
            return entry.get("url") or entry.get("title", "")
        return str(entry)
    return ""


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.post("/search", response_model=SearchResponse)
async def search(req: SearchRequest, request: Request):
    t0 = time.time()

    # Encode queries
    if req.queries and all(q.embedding is not None for q in req.queries):
        query_vectors = _normalize_query_embeddings(req.queries)
    else:
        if any(q.embedding is not None for q in req.queries):
            raise HTTPException(
                status_code=400,
                detail="Do not mix pre-computed embeddings with text/image queries in one request.",
            )
        query_vectors = _encode_queries(req.queries, req.instruction)
    t_encode = time.time() - t0

    # Search through the configured backend.
    backend = _state["backend"]
    backend.set_nprobe(req.nprobe)

    # Over-fetch when filtering to ensure enough results after filtering.
    # Meta pages can be the majority of raw hits, so articles_only needs more.
    if req.articles_only:
        fetch_k = req.n_docs * 10
    elif req.min_tile_height:
        fetch_k = req.n_docs * 5
    else:
        fetch_k = req.n_docs
    article_filter = None
    if req.department:
        # Department pre-filter: the backend scores only that department's
        # vectors (FAISS: IDSelector; Qdrant: payload filter) — a real
        # pre-filter, not post-filtering, so n_docs results are guaranteed
        # when the department has enough tiles.
        article_filter = _department_article_ids(req.department)
    try:
        raw = backend.raw_search(
            query_vectors,
            fetch_k,
            min_tile_height=req.min_tile_height,
            article_ids=article_filter,
            filter_cache_key=f"dept:{req.department}" if req.department else None,
        )
    finally:
        backend.reset_nprobe()
    t_search = time.time() - t0 - t_encode

    # Hybrid: fuse FAISS visual results with BM25 text results via RRF
    if req.hybrid and _state.get("bm25") and _state["bm25"].loaded:
        from .hybrid import reciprocal_rank_fusion

        for qi in range(len(req.queries)):
            query_text = req.queries[qi].text
            if not query_text:
                continue
            hits_by_vid = {hit["vector_id"]: hit for hit in raw[qi]}
            faiss_ranked = [(hit["vector_id"], hit["score"]) for hit in raw[qi]]
            bm25_ranked = _state["bm25"].search(query_text, k=fetch_k)
            fused = reciprocal_rank_fusion([faiss_ranked, bm25_ranked])[:fetch_k]

            # BM25 can rank a vector the dense search never returned, and that
            # is most of what hybrid retrieval is for. Those ids carry no
            # SearchHit, so ask the backend for their metadata in one call
            # rather than dropping them.
            missing = [vid for vid, _ in fused if vid not in hits_by_vid]
            if missing:
                for hit in backend.hits_for(missing):
                    hits_by_vid[hit["vector_id"]] = hit

            fused_hits = []
            for vid, rrf_score in fused:
                hit = hits_by_vid.get(vid)
                if hit is None:
                    continue  # unknown to this index; nothing to serve for it
                fused_hits.append({**hit, "score": float(rrf_score)})
            raw[qi] = fused_hits

    # Build results
    tiles_dir = _state.get("tiles_dir", "")

    # Budget for on-demand renders across the whole request. A render is a
    # Chrome page load under a process-global lock, bounded only by
    # PIXELRAG_RENDER_TIMEOUT (120s by default), and nothing else caps how many
    # one request can ask for: at this endpoint's own limits (32 queries,
    # n_docs <= 1000) a single include_images request could queue tens of
    # thousands of them, stalling every other caller's renders behind the same
    # lock. Past the budget a hit is returned without its image — what a failed
    # render or a missing tile already yields. /tile only serves existing files;
    # a never-rendered, budget-skipped hit remains unavailable there. Cache hits
    # are cheap and don't spend the budget.
    ondemand = _state.get("ondemand")
    renders_left = _MAX_ONDEMAND_RENDERS

    results = []
    for qi in range(len(req.queries)):
        hits = []
        for r in raw[qi]:
            vid = r["vector_id"]
            th = r["tile_height"]
            if req.min_tile_height and th < req.min_tile_height:
                continue
            aid = r["article_id"]
            url = _resolve_url(aid)
            if req.articles_only and _is_meta(url):
                continue
            ti = r["tile_index"]
            ci = r["chunk_index"]
            tile_path = _resolve_path(aid, ti, ci)
            img_b64 = None
            if req.include_images and tile_path and os.path.exists(tile_path):
                with open(tile_path, "rb") as fp:
                    img_b64 = base64.b64encode(fp.read()).decode()
            elif req.include_images and ondemand is not None:
                cached = ondemand.cached_chunk_path(aid, ti, ci) is not None
                if cached or renders_left > 0:
                    if not cached:
                        renders_left -= 1
                    # Render off the event loop: _ondemand_chunk_b64 -> render_url uses
                    # asyncio.run(), which raises "cannot be called from a running event
                    # loop" if invoked directly here. Offload to a worker thread.
                    img_b64 = await asyncio.to_thread(
                        _ondemand_chunk_b64, aid, ti, ci, th
                    )
            # Expose a relative tile path, not the absolute server filesystem
            # path (avoids leaking the host's directory layout; clients fetch
            # tiles via /tile/{article_id}/{tile_index}/{chunk_index}).
            rel_path = tile_path
            if tiles_dir:
                candidate = os.path.relpath(tile_path, tiles_dir)
                if not candidate.startswith(".."):
                    rel_path = candidate
            hits.append(
                Hit(
                    score=r["score"],
                    vector_id=vid,
                    article_id=aid,
                    tile_index=ti,
                    chunk_index=ci,
                    y_offset=r["y_offset"],
                    tile_height=th,
                    path=rel_path,
                    url=url,
                    article_pages=_article_pages(aid),
                    image_base64=img_b64,
                )
            )
            if len(hits) >= req.n_docs:
                break
        results.append(QueryResult(hits=hits))

    logger.info(
        "Search: %d queries, n_docs=%d, encode=%.3fs, search=%.3fs, total=%.3fs",
        len(req.queries),
        req.n_docs,
        t_encode,
        t_search,
        time.time() - t0,
    )

    _log_query(req, _request_id_ctx.get(), request.headers.get("X-Source"))

    return SearchResponse(results=results)


@app.get("/status", response_model=StatusResponse)
async def status():
    backend = _state["backend"]
    return StatusResponse(
        total_vectors=backend.ntotal,
        dimension=_state["dimension"],
        nlist=backend.nlist,
        nprobe=backend.nprobe,
        model=_state["model_name"],
        index_dir=_state.get("index_dir", ""),
        tiles_dir=_state.get("tiles_dir", ""),
        index_built_at=_state["index_built_at"],
        index_size_bytes=_state["index_size_bytes"],
        metadata_size_bytes=_state["metadata_size_bytes"],
    )


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/departments")
async def departments():
    """Departments available for the `department` search filter, with doc counts."""
    dept_to_aids = _state.get("dept_to_aids") or {}
    return {
        "departments": [
            {"name": d, "n_documents": len(aids)}
            for d, aids in sorted(dept_to_aids.items())
        ]
    }


# Bound for the public /reconstruct endpoint: every id returns a full
# `dimension`-length float list, which serializes to ~40 KB of JSON at dim 2048,
# and the first call builds a direct map over the whole index. Real callers
# debug a handful of vectors at a time.
_MAX_RECONSTRUCT_IDS = 256


class ReconstructRequest(BaseModel):
    vector_ids: list[int | str] = Field(max_length=_MAX_RECONSTRUCT_IDS)


@app.post("/reconstruct")
async def reconstruct(req: ReconstructRequest):
    """Reconstruct stored embeddings by vector_id (for alignment debugging)."""
    return {"embeddings": _state["backend"].reconstruct(req.vector_ids)}


@app.get("/tile")
async def tile(path: str):
    """Serve a tile image by its local path (legacy, use /tile/{article_id}/{tile_index}/{chunk_index} instead)."""
    tiles_root = os.path.realpath(_state.get("tiles_dir", "./tiles"))
    resolved = os.path.realpath(path)
    if not os.path.isabs(path):
        # /search returns paths relative to tiles_dir, so resolve against it
        # rather than the process working directory.
        under_tiles = os.path.realpath(os.path.join(tiles_root, path))
        # Prefer the path under tiles_dir. Fall back to the old
        # working-directory path only when a file actually exists there;
        # if neither exists, stay with the tiles_dir path so a missing tile
        # gets a 404 instead of a misleading 403. The containment check
        # below runs on whichever path is picked.
        if os.path.isfile(under_tiles) or not os.path.isfile(resolved):
            resolved = under_tiles
    # Compare whole path components: a plain string-prefix check would let a
    # sibling such as "<tiles_dir>_private" through.
    if not Path(resolved).is_relative_to(tiles_root):
        raise HTTPException(status_code=403, detail="Path not under tiles directory")
    if not os.path.isfile(resolved):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(resolved, media_type="image/png")


@app.get("/tile/{article_id}/{tile_index}/{chunk_index}")
async def tile_by_id(article_id: int, tile_index: int, chunk_index: int):
    """Serve a materialized tile or an already-cached on-demand chunk.

    Never renders on a cache miss. Cached chunks are served raw, including any
    last-chunk padding; /search can trim that padding using indexed tile_height.
    """
    if min(article_id, tile_index, chunk_index) < 0:
        raise HTTPException(status_code=404, detail="Tile not found")
    path = _resolve_path(article_id, tile_index, chunk_index)
    if not os.path.isfile(path):
        ondemand = _state.get("ondemand")
        cached = (
            ondemand.cached_chunk_path(article_id, tile_index, chunk_index)
            if ondemand is not None
            else None
        )
        if cached is not None:
            try:
                resolved = Path(cached).resolve()
                cache_root = Path(ondemand.cache_dir).resolve()
            except (OSError, RuntimeError):
                # Unresolvable paths (including symlink loops) are cache misses.
                raise HTTPException(status_code=404, detail="Tile not found") from None
            if resolved.is_relative_to(cache_root):
                path = str(resolved)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Tile not found")
    media_type = "image/jpeg" if path.endswith((".jpg", ".jpeg")) else "image/png"
    return FileResponse(path, media_type=media_type)


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------


def load(args):
    """Load index, metadata, model, and articles.json."""
    _init_query_log()
    import torch

    device = args.device
    dtype = torch.float32 if device == "cpu" else torch.bfloat16

    # Load summary (index loading itself lives in the backend: FaissBackend
    # honors PIXELRAG_INDEX_MMAP for memory-mapped multi-100G indexes).
    summary_path = os.path.join(args.index_dir, "summary.json")
    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)

    from .backends import make_backend

    t0 = time.time()
    backend = make_backend(args, summary)
    logger.info(
        "Loaded %s backend: %d vectors in %.1fs",
        backend.name,
        backend.ntotal,
        time.time() - t0,
    )

    # Load articles.json
    logger.info("Loading articles.json from %s...", args.articles_json)
    with open(args.articles_json) as f:
        articles = json.load(f)
    logger.info("Loaded %d article slugs", len(articles))

    # Department → article ids, for the `department` search filter. Older
    # indexes (or web/kiwix sources) have no "department" key — the map stays
    # empty and filtered requests get a clear 400.
    dept_to_aids: dict[str, list[int]] = {}
    for aid, a in enumerate(articles):
        dept = a.get("department", "") if isinstance(a, dict) else ""
        if dept:
            dept_to_aids.setdefault(dept, []).append(aid)
    if dept_to_aids:
        logger.info(
            "Departments: %s",
            ", ".join(f"{d}({len(v)})" for d, v in sorted(dept_to_aids.items())),
        )

    # Load embedding model
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    logger.info("Loading model %s on device=%s dtype=%s...", args.model, device, dtype)
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model,
        trust_remote_code=True,
        dtype=dtype,
    )
    adapter_path = getattr(args, "peft_adapter", None)
    if adapter_path:
        from peft import PeftModel

        logger.info("Loading LoRA adapter from %s...", adapter_path)
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
        logger.info("LoRA adapter merged")
    model = model.to(device).eval()
    logger.info("Model loaded")

    index_path = os.path.join(args.index_dir, "index.faiss")
    metadata_path = os.path.join(args.index_dir, "metadata.npz")
    if os.path.exists(index_path):
        index_size = os.path.getsize(index_path)
        index_built_at = datetime.fromtimestamp(
            os.path.getmtime(index_path), tz=timezone.utc
        ).isoformat()
    else:
        index_size = 0
        built_path = summary_path if os.path.exists(summary_path) else args.index_dir
        index_built_at = datetime.fromtimestamp(
            os.path.getmtime(built_path), tz=timezone.utc
        ).isoformat()
    meta_size = os.path.getsize(metadata_path) if os.path.exists(metadata_path) else 0

    _state.update(
        {
            "backend": backend,
            "articles": articles,
            "dept_to_aids": {d: np.asarray(v) for d, v in dept_to_aids.items()},
            "processor": processor,
            "model": model,
            "device": device,
            "model_name": args.model,
            "index_dir": args.index_dir,
            "tiles_dir": args.tiles_dir,
            "dimension": backend.dimension,
            "index_built_at": index_built_at,
            "index_size_bytes": index_size,
            "metadata_size_bytes": meta_size,
            "ondemand": None,
        }
    )

    # Optional: render tile images on demand from a kiwix ZIM instead of reading a
    # materialized (multi-TB) tiles/ dir. Only retrieved pages get rendered + cached.
    if getattr(args, "render_on_demand", False):
        from .render_ondemand import OnDemandTiles

        book = _require_kiwix_book(args)
        cache = os.path.join(args.tiles_dir or "./tiles_cache", "_ondemand")
        _state["ondemand"] = OnDemandTiles(args.kiwix_url, book, cache)
        logger.info(
            "On-demand tile rendering enabled (kiwix=%s book=%s cache=%s)",
            args.kiwix_url,
            book,
            cache,
        )

    # Optional: BM25 text index for hybrid search (RRF fusion)
    from .hybrid import load_or_build_bm25

    bm25 = load_or_build_bm25(args.index_dir, args.articles_json)
    _state["bm25"] = bm25


def _derive_kiwix_book(kiwix_url: str) -> str:
    """Read the kiwix-serve catalog and return the /content/<book> id, or "".

    Only kiwix-serve publishes this catalog. The bundled ``zim_server`` and
    ``zim_server_async`` answer every path out of the ZIM itself, so the
    request 404s there and the id has to come from --zim-book.
    """
    import re
    import urllib.request

    try:
        with urllib.request.urlopen(
            kiwix_url.rstrip("/") + "/catalog/v2/entries", timeout=10
        ) as r:
            xml = r.read().decode()
        m = re.search(r'href="/content/([^"/]+)"', xml)
        if m:
            return m.group(1)
        logger.warning(
            "render-on-demand: no /content/<book> in the catalog at %s", kiwix_url
        )
    except Exception as e:
        # Unreachable host, 404 (not kiwix-serve), timeout, undecodable body:
        # report which, so this is distinguishable from an empty catalog.
        logger.warning("render-on-demand: catalog at %s unreadable: %s", kiwix_url, e)
    return ""


def _require_kiwix_book(args) -> str:
    """The /content/<book> id for on-demand renders, or exit saying how to set it.

    Without an id every render requests ``/content//<title>`` and publishes
    whatever that returns — a 404 body renders and chunks like any other short
    page — as the article's tiles, cached for every later hit. The id is not
    optional, so a run that cannot determine one has to stop at startup rather
    than report a feature that cannot address any content as enabled.
    """
    book = args.zim_book or _derive_kiwix_book(args.kiwix_url)
    if not book:
        raise SystemExit(
            f"render-on-demand: no kiwix book id for {args.kiwix_url} — pass "
            "--zim-book. It is auto-derived from /catalog/v2/entries, which "
            "only kiwix-serve publishes (see the warning above for why this "
            "one could not be read)."
        )
    return book


def _ondemand_chunk_b64(
    article_id: int, tile_index: int, chunk_index: int, tile_height: int
):
    """Render+chunk the page on demand and return the chunk as base64 PNG."""
    od = _state.get("ondemand")
    if od is None:
        return None
    p = od.chunk_path(article_id, _resolve_url(article_id), tile_index, chunk_index)
    if not p or not os.path.exists(p):
        return None
    import io

    from PIL import Image

    im = Image.open(p)
    # The on-demand render captures a full tile_height; trim the (padded) last
    # chunk back to the height the index recorded so it matches the built tile.
    if tile_height and im.height > tile_height:
        im = im.crop((0, 0, im.width, tile_height))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def main():
    parser = argparse.ArgumentParser(description="PixelRAG FAISS Search API")
    parser.add_argument(
        "--index-dir", default=os.environ.get("PIXELRAG_INDEX_DIR", "./index")
    )
    parser.add_argument(
        "--tiles-dir",
        default=os.environ.get("PIXELRAG_TILES_DIR"),
        help="Tiles directory (default: <index-dir>/tiles if it exists, else ./tiles)",
    )
    parser.add_argument(
        "--articles-json",
        default=os.environ.get("PIXELRAG_ARTICLES_JSON"),
        help="Articles file (default: <index-dir>/articles.json if it exists, "
        "else ./articles.json)",
    )
    parser.add_argument(
        "--backend",
        choices=["faiss", "qdrant"],
        default=None,
        help="Vector backend (default: read from index summary.json, else faiss)",
    )
    parser.add_argument(
        "--qdrant-url", default=None, help="Qdrant server/Cloud URL (qdrant backend)"
    )
    parser.add_argument(
        "--qdrant-api-key",
        default=os.environ.get("QDRANT_API_KEY"),
        help="Qdrant API key",
    )
    parser.add_argument(
        "--qdrant-client-config",
        help="Path to a JSON object of QdrantClient constructor arguments",
    )
    parser.add_argument(
        "--collection",
        default=None,
        help="Qdrant collection name (default: from summary.json, else 'pixelrag')",
    )
    parser.add_argument("--model", default="Qwen/Qwen3-VL-Embedding-2B")
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "mps"],
        default="cpu",
        help="Device to run inference on: cpu (default), cuda, or mps",
    )
    parser.add_argument(
        "--peft-adapter",
        default=None,
        help="Path to PEFT/LoRA adapter directory (merged at load time)",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=30001)
    parser.add_argument(
        "--render-on-demand",
        action="store_true",
        help="Render tile images on demand from a kiwix ZIM (no materialized tiles/ dir). "
        "Requires a running kiwix-serve (see --kiwix-url).",
    )
    parser.add_argument(
        "--kiwix-url",
        default=os.environ.get("PIXELRAG_KIWIX_URL", "http://localhost:30900"),
        help="Base URL of a running kiwix-serve, for --render-on-demand",
    )
    parser.add_argument(
        "--zim-book",
        default=os.environ.get("PIXELRAG_ZIM_BOOK"),
        help="kiwix book id for /content/<book>/ (auto-derived from --kiwix-url if omitted)",
    )
    args = parser.parse_args()
    # `pixelrag index build` writes both next to the index, so look there first.
    if args.articles_json is None:
        candidate = os.path.join(args.index_dir, "articles.json")
        args.articles_json = (
            candidate if os.path.exists(candidate) else "./articles.json"
        )
    if args.tiles_dir is None:
        candidate = os.path.join(args.index_dir, "tiles")
        args.tiles_dir = candidate if os.path.isdir(candidate) else "./tiles"
    if args.qdrant_client_config:
        with open(args.qdrant_client_config) as f:
            args.qdrant_client_config = json.load(f)

    load(args)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
