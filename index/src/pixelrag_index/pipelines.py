"""End-to-end pipeline: source -> ingest -> chunk -> embed -> build."""

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from .config import load_config, make_source

logger = logging.getLogger("pixelrag-index")

# Suffix for a capture held aside during Stage 1. Deliberately not a
# ``.png.tiles`` name, so no stage picks a held copy up while it waits.
_HELD_SUFFIX = ".incomplete"


def _local_path(path: str | None, url: str | None) -> str:
    """Filesystem path of a local document, or "" for a remote one."""
    if path:
        return path
    if url and url.startswith("file://"):
        from urllib.parse import urlparse
        from urllib.request import url2pathname

        return url2pathname(urlparse(url).path)
    return ""


# An image reference in Markdown, in either syntax: `![alt](chart.png "title")`
# and raw `<img src=chart.png>`, which passes through python-markdown verbatim and
# so arrives spelled however the author wrote it.
_MD_IMAGE = re.compile(
    r"""!\[[^\]]*\]\(\s*<?([^)\s>]+)"""
    r"""|<img\b[^>]*?\bsrc\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'`<>=]+))""",
    re.IGNORECASE,
)


def _embedded_images(path: str) -> list[Path]:
    """Local image files a Markdown document renders into its own tiles.

    Only images: a link's target is not drawn into the capture, just its text.
    Over-matching is the safe direction here — hashing a file the document does
    not really use costs an occasional re-render, while missing one leaves a
    stale tile that nothing downstream can detect.
    """
    import html as html_mod
    from urllib.parse import unquote, urlsplit

    if not path.lower().endswith(".md"):
        return []
    try:
        content = Path(path).read_text(errors="replace")
    except OSError:
        return []
    base = Path(path).parent
    found = {}
    for match in _MD_IMAGE.finditer(content):
        ref = next((g for g in match.groups() if g), "")
        # Remote, absolute and in-page references have no local file to hash.
        if (
            not ref
            or ref.startswith(("#", "/", "//"))
            or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", ref)
        ):
            continue
        target = (base / unquote(html_mod.unescape(urlsplit(ref).path))).resolve()
        if target.is_file():
            found[str(target)] = target
    return [found[k] for k in sorted(found)]


def _source_hash(doc) -> str | None:
    """SHA-256 of a local document and the images it embeds, or None if unreadable.

    A content hash rather than an mtime: a fresh clone or a copied corpus gets
    new mtimes, and would re-render every document for nothing.

    A Markdown document's tiles show its images, so editing one of those changes
    the capture while leaving the document's own bytes alone. The images are
    folded in, or that edit is invisible to the cache.

    A document that embeds nothing keeps the digest of its own bytes unchanged,
    so manifests written before this stay valid and only documents that actually
    have images pay a one-time re-render.
    """
    path = _local_path(doc.path, doc.url)
    if not path:
        return None
    try:
        with open(path, "rb") as f:
            own = hashlib.file_digest(f, "sha256")
        images = _embedded_images(path)
        if not images:
            return own.hexdigest()
        digest = hashlib.sha256(own.digest())
        for image in images:
            # The name matters too: swapping two images round changes the page.
            digest.update(image.name.encode("utf-8", "surrogateescape"))
            with open(image, "rb") as f:
                digest.update(hashlib.file_digest(f, "sha256").digest())
        return digest.hexdigest()
    except OSError:
        return None


def _needs_render(
    tiles_dir: Path, idx: int, doc, source_hash: str | None = None
) -> bool:
    """True if {idx}.png.tiles must be (re)rendered for doc.

    An existing tile directory is reusable only if its manifest parses and
    records the same source document (``source``, falling back to the legacy
    ``url`` field) as the doc that now occupies position ``idx``. Position
    indices shift whenever the source set changes between runs (a file added,
    removed, or renamed) — reusing the directory then would silently pair one
    document's pixels with another document's metadata. On mismatch the stale
    directory is removed and re-rendered; corrupt manifests (e.g. a crash
    mid-write) are likewise re-rendered instead of poisoning later stages.
    Explicitly incomplete captures are re-rendered too, and so are captures of
    a local file whose content has changed since (``source_hash``). Both are
    held aside rather than deleted (see ``_restore_unrendered``) — they are
    still the article's only copy until something replaces them. A missing
    ``complete`` field is legacy/unknown and does not invalidate the cache. A
    manifest without a hash is judged by whether the file is newer than it.
    """
    tile_dir = tiles_dir / f"{idx}.png.tiles"
    manifest_path = tile_dir / "tiles.json"
    if not manifest_path.exists():
        return True
    expected = doc.url or doc.path
    try:
        manifest = json.loads(manifest_path.read_text())
        recorded = manifest.get("source") or manifest.get("url")
    except (json.JSONDecodeError, OSError):
        logger.warning("  Corrupt manifest in %s — re-rendering", tile_dir.name)
        recorded = None
    if recorded == expected:
        if source_hash is None:
            edited = False
        elif "source_hash" in manifest:
            edited = manifest["source_hash"] != source_hash
        else:
            source_mtime = os.path.getmtime(_local_path(doc.path, doc.url))
            edited = source_mtime > manifest_path.stat().st_mtime
        if manifest.get("complete") is not False and not edited:
            return False
        logger.warning(
            "  %s in %s — re-rendering",
            "Outdated capture" if edited else "Incomplete capture",
            tile_dir.name,
        )
        # Clear the slot without destroying the capture. The renderer has to
        # start from an empty directory (surviving tiles or chunks would let a
        # later stage reuse obsolete data), but a re-render that fails must not
        # leave the article with nothing — _restore_unrendered puts this copy
        # back if the slot is still empty after Stage 1. Propagate failures.
        held = tile_dir.with_name(tile_dir.name + _HELD_SUFFIX)
        shutil.rmtree(held, ignore_errors=True)  # leftover from an aborted run
        os.replace(tile_dir, held)
        return True
    elif recorded is not None:
        logger.warning(
            "  %s was rendered from %r but position %d now holds %r — "
            "re-rendering (source set changed between runs; use --force "
            "for a clean rebuild)",
            tile_dir.name,
            recorded,
            idx,
            expected,
        )
    shutil.rmtree(tile_dir, ignore_errors=True)
    return True


def _restore_unrendered(tiles_dir: Path) -> set[str]:
    """Put back held captures that a run did not replace; return their names.

    _needs_render holds an incomplete or outdated capture aside so the renderer
    starts from an empty slot. The render can then fail without failing the
    build — a dead site, a wedged Chrome, or an exception the stage logs and
    steps past — and the article would be left with no capture at all, which is
    worse than the one it had. A slot counts as replaced only once it has a
    manifest; an empty or half-written directory is discarded in favour of the
    old copy.

    Runs at the end of Stage 1 over every held copy, not just this run's, so a
    build that died mid-stage has its copies reinstated by the next one rather
    than stranded under a name nothing reads.
    """
    restored = set()
    for held in sorted(tiles_dir.glob(f"*.png.tiles{_HELD_SUFFIX}")):
        live = held.with_name(held.name[: -len(_HELD_SUFFIX)])
        if (live / "tiles.json").is_file():
            shutil.rmtree(held, ignore_errors=True)
            continue
        logger.warning(
            "  Re-render left no capture in %s — restoring the previous "
            "one (it is the only copy of this article)",
            live.name,
        )
        shutil.rmtree(live, ignore_errors=True)
        os.replace(held, live)
        restored.add(live.name)
    return restored


def _drop_removed(tiles_dir: Path, n_docs: int) -> None:
    """Delete tile directories at positions the source no longer reaches.

    _needs_render only visits positions that still hold a document. When the
    source shrinks, the directories past its end keep their manifests, and the
    embedders index every directory they find.
    """
    for tile_dir in sorted(tiles_dir.glob("*.png.tiles")):
        position = tile_dir.name.removesuffix(".png.tiles")
        if position.isdecimal() and int(position) >= n_docs:
            logger.info(
                "  Dropping %s: the source now has %d documents", tile_dir.name, n_docs
            )
            shutil.rmtree(tile_dir)


def _department_of(article: dict, source_root: str) -> str:
    """Department = first sub-directory under the source root holding the file.

    Files directly under the root, non-local documents (web URLs), or paths
    outside the root have no department ("").
    """
    raw = _local_path(article.get("path"), article.get("url"))
    if not raw or not source_root:
        return ""
    try:
        rel = Path(raw).resolve().relative_to(Path(source_root).expanduser().resolve())
    except ValueError:
        return ""
    return rel.parts[0] if len(rel.parts) > 1 else ""


def build(config: dict, limit: int | None = None, force: bool = False) -> Path:
    """Build a searchable FAISS index from a document source.

    Stages: source → ingest (render) → chunk → embed → build index
    """
    import itertools

    if limit is not None and limit < 1:
        raise ValueError("limit must be a positive integer")

    index_cfg = config.get("index", {})
    backend = index_cfg.get("backend", "faiss")
    flat = index_cfg.get("flat", False)
    if not isinstance(flat, bool):
        raise TypeError("index.flat must be a boolean")
    if flat and (backend != "faiss" or index_cfg.get("pq_m")):
        raise ValueError("index.flat requires FAISS without product quantization")

    source = make_source(config)
    try:
        docs = list(itertools.islice(source, limit)) if limit else list(source)
    finally:
        if hasattr(source, "close"):
            source.close()
    output = Path(config.get("output", "./index"))
    tiles_dir = output / "tiles"
    embeddings_dir = output / "embeddings"
    # Copy so the pop/setdefault below never mutate the caller's dict (or the
    # module-level DEFAULT_CONFIG when the yaml has no `ingest:` section).
    ingest_cfg = dict(config.get("ingest", {}))
    # Wait for network idle by default only for the `web` source (arbitrary
    # external URLs), where JS-rendered SPAs fetch content after `load` and
    # would otherwise produce blank/incomplete tiles. Everything else — kiwix
    # (localhost), local text docs (file://) — has its assets ready before
    # `load` fires (see docs/screenshot-throughput-optimization.md), and the
    # idle wait would cost >=500ms per page AND disqualify the turbo capture
    # path (cdp.py forces the standard path when wait_network_idle is set).
    # An explicit `ingest: {wait_network_idle: ...}` in pixelrag.yaml wins.
    if config.get("source", {}).get("type") == "web":
        ingest_cfg.setdefault("wait_network_idle", True)
    embed_cfg = config.get("embed", {})
    device = embed_cfg.get("device", "cpu")
    width = embed_cfg.get("max_chunk_width")
    if width is not None and (not isinstance(width, int) or width < 28):
        raise ValueError(
            "embed.max_chunk_width must be an integer of at least 28 pixels"
        )

    if force:
        for d in (tiles_dir, embeddings_dir):
            if d.exists():
                shutil.rmtree(d)
    tiles_dir.mkdir(parents=True, exist_ok=True)
    embeddings_dir.mkdir(parents=True, exist_ok=True)

    # Recover captures held by an interrupted build before checking source
    # identity. Otherwise a failed render can restore a previous occupant's
    # tiles into a reassigned slot and stamp them with the new document's path.
    _restore_unrendered(tiles_dir)

    # Stage 1: Render documents to tiles
    # Use sequential integer IDs as tile directory names so embed/serve can map them
    from pixelrag_render.render import render_pdf, render_urls

    logger.info("Stage 1/4: Rendering %d documents to tiles...", len(docs))

    # Collect documents into batches by type
    url_docs = []
    pdf_docs = []
    image_docs = []
    text_docs = []
    articles = []  # id → metadata mapping for serve
    # Hashed before anything renders, so a file edited during the build still
    # differs from its recorded hash on the next run.
    source_hashes = [_source_hash(doc) for doc in docs]

    for doc in docs:
        idx = len(articles)
        articles.append(
            {
                "id": str(doc.id),
                "url": doc.url,
                "path": doc.path,
                "metadata": doc.metadata or {},
            }
        )
        if doc.url:
            url_docs.append((idx, doc))
        elif doc.path and doc.path.lower().endswith(".pdf"):
            pdf_docs.append((idx, doc))
        elif doc.path and (doc.metadata or {}).get("type") == "text":
            text_docs.append((idx, doc))
        elif doc.path:
            image_docs.append((idx, doc))

    # Render URL batch — skip already-captured articles
    if url_docs:
        new_url_docs = [
            (idx, d)
            for idx, d in url_docs
            if _needs_render(tiles_dir, idx, d, source_hashes[idx])
        ]
        if new_url_docs:
            urls = [d.url for _, d in new_url_docs]
            stems = [str(idx) for idx, _ in new_url_docs]
            backend = ingest_cfg.pop("backend", "cdp")
            render_urls(
                urls, str(tiles_dir), backend=backend, stems=stems, **ingest_cfg
            )
        skipped = len(url_docs) - len(new_url_docs)
        logger.info(
            "  Rendered %d URLs (%d skipped, already exist)", len(new_url_docs), skipped
        )

    # Render text files (.md, .txt) — convert to styled HTML, then render via CDP
    if text_docs:
        import html as html_mod
        import re
        import tempfile
        from urllib.parse import unquote, urlsplit

        import markdown as md_lib

        # Without the doctype Chrome uses quirks mode and stretches the body to the
        # tile-high viewport, so a short note is captured with blank space below it.
        _HTML_TEMPLATE = (
            "<!DOCTYPE html>"
            '<html><head><meta charset="utf-8"><style>'
            "body { font-family: -apple-system, system-ui, 'Segoe UI', Helvetica, Arial, sans-serif; "
            "max-width: 860px; margin: 40px auto; padding: 20px; line-height: 1.6; "
            "color: #1f2328; font-size: 16px; } "
            "h1, h2, h3 { border-bottom: 1px solid #d1d9e0; padding-bottom: 0.3em; } "
            "h1 { font-size: 2em; } h2 { font-size: 1.5em; } h3 { font-size: 1.25em; } "
            "code { background: #eff1f3; padding: 0.2em 0.4em; border-radius: 6px; font-size: 85%%; "
            "font-family: ui-monospace, 'SFMono-Regular', Menlo, Consolas, monospace; } "
            "pre { background: #f6f8fa; padding: 16px; border-radius: 6px; overflow-x: auto; } "
            "pre code { background: none; padding: 0; } "
            "table { border-collapse: collapse; width: 100%%; margin: 16px 0; } "
            "th, td { border: 1px solid #d1d9e0; padding: 6px 13px; } "
            "th { background: #f6f8fa; font-weight: 600; } "
            "a { color: #0969da; text-decoration: none; } "
            "blockquote { border-left: 4px solid #d1d9e0; margin: 0; padding: 0 16px; color: #59636e; } "
            "img { max-width: 100%%; } "
            "hr { border: none; border-top: 1px solid #d1d9e0; margin: 24px 0; } "
            "</style></head><body>"
        )

        def _resolve_relative_paths(html_str: str, base_dir: str) -> str:
            """Rewrite relative src/href paths to file:// so the browser can load them."""

            def _repl(m: re.Match) -> str:
                # Quoted and unquoted values are separate groups, since an unquoted
                # one has no quote character to echo back.
                attr = m.group(1)
                quote = m.group(2) or '"'
                url = m.group(3) if m.group(3) is not None else m.group(4)
                decoded = html_mod.unescape(url)
                if decoded.startswith(("//", "#")) or re.match(
                    r"^[A-Za-z][A-Za-z0-9+.-]*:", decoded
                ):
                    return m.group(0)
                parts = urlsplit(decoded)
                if not parts.path:
                    return m.group(0)
                # Split URL components before decoding the file name. A literal
                # encoded # or ? belongs to the name, while a fragment or query
                # must remain part of the URL for the browser.
                path = unquote(parts.path)
                resolved = (Path(base_dir) / path).resolve()
                uri = resolved.as_uri()
                if parts.query:
                    uri += "?" + parts.query
                if parts.fragment:
                    uri += "#" + parts.fragment
                return f"{attr}={quote}{html_mod.escape(uri, quote=True)}{quote}"

            # Only look inside tags. Inline code and prose keep their quotes
            # unescaped, so `src="x.png"` can also appear as visible text.
            #
            # Raw HTML passes through python-markdown verbatim, so the attribute is
            # spelled however the author wrote it: `SRC=`, no quotes, spaces around
            # the `=`. An unrecognised spelling is not rewritten, and the page is
            # rendered from a temp directory, so the browser resolves the relative
            # path there, finds nothing, and the tile is embedded with the image
            # missing — the picture being the content that a visual index is for.
            attribute = re.compile(
                # An unquoted value stops at whitespace and cannot hold a quote,
                # backtick, angle bracket or `=`.
                r"""(src|href)\s*=\s*(?:(["'])([^"']+)\2|([^\s"'`<>=]+))"""
                # Other quoted values are matched whole and kept as they are, so
                # `title="src='x.png'"` is not mistaken for an attribute.
                r"""|"[^"]*"|'[^']*'""",
                re.IGNORECASE,
            )
            return re.sub(
                r"""<[A-Za-z](?:[^<>"']|"[^"]*"|'[^']*')*>""",
                lambda tag: attribute.sub(
                    lambda m: _repl(m) if m.group(1) else m.group(0),
                    tag.group(0),
                ),
                html_str,
            )

        text_urls = []
        text_stems = []

        with tempfile.TemporaryDirectory(prefix="pixelrag_text_") as tmp_dir:
            for idx, doc in text_docs:
                if not _needs_render(tiles_dir, idx, doc, source_hashes[idx]):
                    continue
                src_path = Path(doc.path)
                content = src_path.read_text(errors="replace")
                ext = (doc.metadata or {}).get("extension", src_path.suffix.lower())
                if ext == ".md":
                    body = md_lib.markdown(
                        content, extensions=["tables", "fenced_code"]
                    )
                else:
                    body = f"<pre>{html_mod.escape(content)}</pre>"
                body = _resolve_relative_paths(body, str(src_path.parent))
                html_content = f"{_HTML_TEMPLATE}{body}</body></html>"
                html_path = Path(tmp_dir) / f"{idx}.html"
                html_path.write_text(html_content)
                text_urls.append(f"file://{html_path.resolve()}")
                text_stems.append(str(idx))

            if text_urls:
                text_ingest = {k: v for k, v in ingest_cfg.items() if k != "backend"}
                render_urls(
                    text_urls,
                    str(tiles_dir),
                    backend="cdp",
                    stems=text_stems,
                    **text_ingest,
                )
        logger.info("  Rendered %d text files (.md/.txt)", len(text_docs))

    # Render PDFs — use idx as tile directory name (like URLs) so directory
    # names are always the numeric article_id.
    for idx, doc in pdf_docs:
        if not _needs_render(tiles_dir, idx, doc, source_hashes[idx]):
            continue  # already rendered for this same document
        try:
            render_pdf(doc.path, str(tiles_dir), stem=str(idx))
        except Exception as e:
            logger.warning("  FAILED PDF %s: %s", doc.id, e)
    if pdf_docs:
        logger.info("  Rendered %d PDFs", len(pdf_docs))

    # Render local images (PNG/JPG) — copy/resize into the tile directory structure
    if image_docs:
        from PIL import Image as PILImage
        from PIL import ImageOps

        _MAX_WIDTH = 4000  # cap large images to avoid VRAM pressure during embedding

        for idx, doc in image_docs:
            if not _needs_render(tiles_dir, idx, doc, source_hashes[idx]):
                continue
            tile_dir = tiles_dir / f"{idx}.png.tiles"
            tile_dir.mkdir(parents=True, exist_ok=True)
            try:
                # Apply the display orientation before measuring or resizing pixels.
                with PILImage.open(doc.path) as source_image:
                    img = ImageOps.exif_transpose(source_image)
                # JPEG has no alpha: composite transparent images onto white
                # before dropping the channel. A bare convert("RGB") maps
                # fully-transparent pixels to their underlying RGB — black for
                # typical chart/logo exports — turning them into dark garbage.
                if img.mode in ("RGBA", "LA", "PA") or (
                    img.mode == "P" and "transparency" in img.info
                ):
                    rgba = img.convert("RGBA")
                    background = PILImage.new("RGB", rgba.size, "white")
                    background.paste(rgba, mask=rgba.getchannel("A"))
                    img = background
                else:
                    img = img.convert("RGB")
                # Resize if too wide
                if img.width > _MAX_WIDTH:
                    ratio = _MAX_WIDTH / img.width
                    img = img.resize(
                        (int(img.width * ratio), int(img.height * ratio)),
                        PILImage.LANCZOS,
                    )
                tile_path = tile_dir / "tile_0000.jpg"
                img.save(tile_path, "JPEG", quality=90)
                manifest = {
                    "url": doc.path,
                    "page_height": img.height,
                    "tiles": ["tile_0000.jpg"],
                    "complete": True,
                }
                tmp_tiles = tile_dir / "tiles.json.tmp"
                tmp_tiles.write_text(json.dumps(manifest))
                os.replace(tmp_tiles, tile_dir / "tiles.json")
            except Exception as e:
                logger.warning("  FAILED image %s: %s", doc.id, e)
        logger.info("  Rendered %d local images", len(image_docs))

    restored = _restore_unrendered(tiles_dir)
    # Not when --limit cut the source short, or when it listed nothing: a wrong
    # path should not cost the whole render cache.
    if docs and (limit is None or len(docs) < limit):
        _drop_removed(tiles_dir, len(docs))

    # Write article_id and the source identity into each tile directory's
    # manifests, so the embed pipeline reads the id explicitly instead of
    # guessing from the directory name, and so the next run's _needs_render
    # can detect stale directories after the source set or a document changes.
    # tiles.json always exists here; chunks.json exists only for PDFs (pdf.py
    # writes it at render time, and chunk.py then skips those dirs). For every
    # other source chunks.json is created by Stage 2's chunk.py, which
    # propagates article_id from tiles.json. So write whichever exist now.
    for idx, doc in url_docs + text_docs + pdf_docs + image_docs:
        tile_dir = tiles_dir / f"{idx}.png.tiles"
        stamp = {"article_id": idx, "source": doc.url or doc.path}
        # A restored capture shows an earlier version of the document. Giving it
        # the current hash would stop the next run from trying again.
        if source_hashes[idx] and tile_dir.name not in restored:
            stamp["source_hash"] = source_hashes[idx]
        for manifest_name in ("tiles.json", "chunks.json"):
            manifest_path = tile_dir / manifest_name
            if not manifest_path.exists():
                continue
            try:
                manifest = json.loads(manifest_path.read_text())
            except (json.JSONDecodeError, OSError):
                logger.warning("  Could not stamp unreadable %s", manifest_path)
                continue
            if stamp.items() <= manifest.items():
                continue  # already stamped — skip the rewrite
            manifest.update(stamp)
            # Atomic replace: a crash mid-write must not truncate the manifest
            # (a corrupt tiles.json would otherwise poison every later stage).
            tmp_path = manifest_path.with_name(manifest_name + ".tmp")
            tmp_path.write_text(json.dumps(manifest))
            os.replace(tmp_path, manifest_path)

    # Save articles.json for serve API — title + URL per article.
    # Use the pipeline's sequential *position index* (0, 1, 2, …) rather than
    # int(a["id"]), because local sources use filename stems (e.g. "art_alice")
    # as doc IDs, which are not numeric. int() on a filename stem raises ValueError
    # and crashes the entire index build step.
    articles_path = output / "articles.json"
    source_root = str(config.get("source", {}).get("path", "") or "")
    article_entries = []
    for enum_idx, a in enumerate(articles):
        title = a.get("metadata", {}).get("title", "")
        if not title and a.get("url"):
            title = a["url"].split("/")[-1].replace("_", " ").replace("%20", " ")
        if not title:
            # Fall back to original doc id (e.g. filename stem) as display title
            title = a.get("id", str(enum_idx))
        url = a.get("url", "") or a.get("path", "")
        # Department (from the directory layout of local sources) enables
        # server-side filtered search; empty string means "no department".
        article_entries.append(
            {"title": title, "url": url, "department": _department_of(a, source_root)}
        )
    with open(articles_path, "w") as f:
        json.dump(article_entries, f)
    logger.info(
        "  Saved %d article mappings to %s", len(article_entries), articles_path
    )

    # Stage 2: Chunk tiles (split large tiles into 1024px strips)
    logger.info("Stage 2/4: Chunking tiles...")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pixelrag_embed.chunk",
            "--shard-dir",
            str(tiles_dir),
            "--workers",
            "8",
        ],
        check=True,
    )

    # Stage 3: Embed chunks to vectors
    logger.info("Stage 3/4: Embedding chunks (device=%s)...", device)
    if device in ("cpu", "mps", "auto"):
        # Local embedder: CPU, Apple MPS, or auto-detect
        cmd = [
            sys.executable,
            "-m",
            "pixelrag_embed.embed_cpu",
            "--shard-dir",
            str(tiles_dir),
            "--output-dir",
            str(embeddings_dir),
            "--device",
            device,
        ]
        if "model" in embed_cfg:
            cmd += ["--model", embed_cfg["model"]]
    else:
        # Use GPU embedder (vLLM/sglang)
        cmd = [
            sys.executable,
            "-m",
            "pixelrag_embed.embed",
            "--shard-dir",
            str(tiles_dir),
            "--output-dir",
            str(embeddings_dir),
        ]
        if "gpu_ids" in embed_cfg:
            cmd += ["--gpu-ids", ",".join(str(g) for g in embed_cfg["gpu_ids"])]
        if "model" in embed_cfg:
            cmd += ["--model", embed_cfg["model"]]
        if "backend" in embed_cfg:
            cmd += ["--backend", embed_cfg["backend"]]
    if width is not None:
        cmd += ["--max-chunk-width", str(width)]
    if embed_cfg.get("adapter"):
        cmd += ["--adapter", str(Path(embed_cfg["adapter"]).expanduser())]
    # Pages and queries must be embedded under the same system prompt to land in
    # the same space, and the adapter above was evaluated with a non-default one
    # (see eval/reproduce.sh). Without this the field is silently dropped and the
    # index is built with the default while queries override it.
    if embed_cfg.get("instruction"):
        cmd += ["--instruction", embed_cfg["instruction"]]
    subprocess.run(cmd, check=True)

    # Stage 4: Build the configured search index.
    cmd = [
        sys.executable,
        "-m",
        "pixelrag_embed.index",
        "build",
        "--embeddings-dir",
        str(embeddings_dir),
        "--output-dir",
        str(output),
        "--backend",
        backend,
    ]
    if backend == "qdrant":
        logger.info("Stage 4/4: Building Qdrant collection...")
        if index_cfg.get("qdrant_url"):
            cmd += ["--qdrant-url", index_cfg["qdrant_url"]]
        if index_cfg.get("collection"):
            cmd += ["--collection", index_cfg["collection"]]
        if index_cfg.get("client_config"):
            cmd += ["--qdrant-client-config", index_cfg["client_config"]]
        if index_cfg.get("quantization_config"):
            cmd += [
                "--qdrant-quantization-config",
                index_cfg["quantization_config"],
            ]
        if index_cfg.get("append"):
            cmd += ["--append"]
        if index_cfg.get("recreate"):
            cmd += ["--recreate"]
    elif flat:
        logger.info("Stage 4/4: Building exact FAISS index...")
        cmd += ["--flat"]
    else:
        # Auto-adjust nlist based on vector count (IVF needs nlist <= n_vectors)
        import numpy as np

        npz_files = sorted(embeddings_dir.glob("shard_*.npz"))
        total_vectors = 0
        for f in npz_files:
            with np.load(f, mmap_mode="r") as data:
                total_vectors += data["embeddings"].shape[0]
        nlist = min(4096, max(1, total_vectors // 40))
        logger.info(
            "Stage 4/4: Building FAISS index (%d vectors, nlist=%d)...",
            total_vectors,
            nlist,
        )
        cmd += ["--nlist", str(nlist)]
        if index_cfg.get("pq_m"):
            cmd += ["--pq-m", str(index_cfg["pq_m"])]
            if index_cfg.get("pq_nbits"):
                cmd += ["--pq-nbits", str(index_cfg["pq_nbits"])]
    subprocess.run(cmd, check=True)

    logger.info("Index built at %s", output)
    return output


def main():
    parser = argparse.ArgumentParser(description="Build a visual search index")
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--config", "-c", default=None, help="Path to pixelrag.yaml")
    parser.add_argument(
        "--source", "-s", default=None, help="Source path (overrides config)"
    )
    parser.add_argument(
        "--source-type", default=None, help="Source type (kiwix/web/pdf/local)"
    )
    parser.add_argument("--output", "-o", default=None, help="Output directory")
    parser.add_argument(
        "--device",
        default=None,
        choices=["auto", "cpu", "mps", "cuda"],
        help="Embedding device (default: from config; auto-detects cuda/mps/cpu)",
    )
    parser.add_argument(
        "--limit", "-n", type=int, default=None, help="Max documents to process"
    )
    parser.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Clean output and rebuild from scratch",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    config = load_config(args.config)

    if args.source:
        config.setdefault("source", {})["path"] = args.source
    if args.source_type:
        config.setdefault("source", {})["type"] = args.source_type
    if args.output:
        config["output"] = args.output
    if args.device:
        config.setdefault("embed", {})["device"] = args.device

    if args.command == "build":
        build(config, limit=args.limit, force=args.force)


if __name__ == "__main__":
    main()
