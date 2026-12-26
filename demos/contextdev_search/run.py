"""Find reports with Context.dev, then tile one page of a reviewed local PDF."""

import argparse
import json
import os
import re
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import httpx
from pdf2image.exceptions import (
    PDFPageCountError,
    PDFPopplerTimeoutError,
    PDFSyntaxError,
    PopplerNotInstalledError,
)
from pixelrag_render import render_pdf

USER_AGENT = (
    "PixelRAG/contextdev-search-demo (https://github.com/StarTrail-org/PixelRAG)"
)


def discover(query: str, domain: str, language: str, since: date) -> list[dict]:
    """Search one publisher once. Never open search results automatically."""
    key = os.environ.get("CONTEXT_DEV_API_KEY", "").strip()
    if not re.fullmatch(r"[!-~]+", key):
        raise ValueError(
            "Set CONTEXT_DEV_API_KEY to a printable ASCII key without spaces"
        )
    if not re.fullmatch(r"(?:[a-z0-9-]+\.)+[a-z0-9-]+", domain):
        raise ValueError("Use a bare domain such as example.org")
    if not query.strip() or len(query) > 500:
        raise ValueError("Supply a query of 1 to 500 characters")
    if not language.strip():
        raise ValueError("Supply a language code such as en")
    index = {
        "id": "web",
        "includeDomains": [domain],
        "languages": [language],
        "date": {"from": since.isoformat()},
    }
    try:
        with httpx.Client(
            timeout=30, follow_redirects=False, trust_env=False
        ) as client:
            response = client.post(
                "https://api.context.dev/v1/search",
                headers={"Authorization": f"Bearer {key}", "User-Agent": USER_AGENT},
                json={"query": query, "index": index, "limit": 10},
            )
    except httpx.HTTPError:
        raise RuntimeError("Search request failed") from None
    if response.status_code != 200:
        raise RuntimeError(f"Search failed (HTTP {response.status_code})")
    try:
        data = response.json()
    except ValueError:
        raise RuntimeError("Search returned invalid JSON") from None
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise TypeError("Search returned no results list")

    reports = {}
    for row in data["results"][:10]:
        url = row.get("url") if isinstance(row, dict) else None
        if not isinstance(url, str) or re.search(r"[\s\\\x00-\x1f\x7f]", url):
            continue
        published = row.get("published_at")
        if not isinstance(published, str):
            continue
        try:
            parts = urlsplit(url)
            host = parts.hostname
            port = parts.port
            timestamp = datetime.fromisoformat(published)
            if not timestamp.tzinfo or timestamp.astimezone(UTC).date() < since:
                continue
        except (ValueError, OverflowError):
            continue
        if (
            parts.scheme != "https"
            or port not in (443, None)
            or parts.username is not None
            or not host
            or not (host == domain or host.endswith("." + domain))
            or not parts.path.lower().endswith(".pdf")
        ):
            continue
        report = {"url": url, "published_at": published}
        if isinstance(row.get("title"), str):
            report["title"] = row["title"]
        if any(key in value for value in report.values()):
            raise RuntimeError("Unexpected credential in search results")
        reports.setdefault(url, report)
    if not reports:
        raise RuntimeError("No direct HTTPS PDF links from that publisher")
    return list(reports.values())


def render(output: Path, url: str, pdf: Path, page: int) -> Path:
    """Associate one local PDF page with its selected source, without searching again."""
    reports = json.loads((output / "results.json").read_text(encoding="utf-8"))
    if not isinstance(reports, list):
        raise TypeError("Invalid results.json")
    for rank, report in enumerate(reports, 1):
        if isinstance(report, dict) and report.get("url") == url:
            break
    else:
        raise ValueError("Choose a URL from results.json")
    if not pdf.is_file() or pdf.suffix.lower() != ".pdf" or page < 1:
        raise ValueError("Supply a local PDF and a positive page number")
    target = output / f"report-{rank}-page-{page}.png.tiles"
    if target.exists():
        raise ValueError(f"{target} already exists")
    # A missing page can leave an empty manifest; publish only a complete page tile.
    with TemporaryDirectory(dir=output) as temp:
        try:
            (directory,) = render_pdf(pdf.resolve(), temp, pages=[page], stem="report")
        except PopplerNotInstalledError:
            raise RuntimeError(
                "Install Poppler (pdfinfo and pdftoppm) on PATH"
            ) from None
        except (PDFPageCountError, PDFSyntaxError, PDFPopplerTimeoutError):
            raise RuntimeError("Could not render the selected PDF") from None
        manifest = json.loads((directory / "tiles.json").read_text(encoding="utf-8"))
        if not manifest["tiles"]:
            raise RuntimeError("No tile produced; check the page number")
        (tile,) = manifest["tiles"]
        (directory / "source.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        directory.rename(target)
    return target / tile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("demos/contextdev_search/output")
    )
    commands = parser.add_subparsers(dest="command", required=True)
    search = commands.add_parser("search")
    search.add_argument("query")
    search.add_argument("--domain", required=True, type=str.lower)
    search.add_argument("--language", required=True, type=str.lower)
    search.add_argument("--since", required=True, type=date.fromisoformat)
    tile = commands.add_parser("render")
    tile.add_argument("url", help="Exact source URL selected in results.json")
    tile.add_argument("pdf", type=Path, help="Local copy of that report")
    tile.add_argument("--page", required=True, type=int)
    args = parser.parse_args()
    try:
        if args.command == "search":
            path = args.output / "results.json"
            if path.exists():
                parser.error("Choose a fresh --output directory to start a new search")
            args.output.mkdir(parents=True, exist_ok=True)
            reports = discover(args.query, args.domain, args.language, args.since)
            with path.open("x", encoding="utf-8") as file:
                file.write(json.dumps(reports, indent=2) + "\n")
            print(f"Saved {len(reports)} PDF links to {path}")
        else:
            print(f"Saved {render(args.output, args.url, args.pdf, args.page)}")
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
