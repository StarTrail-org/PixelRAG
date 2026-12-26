"""Find web pages with TinySearch, fetch their text, optionally render screenshots."""

import argparse
import asyncio
import ipaddress
import json
import os
import socket
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import httpx

SEARCH_URL = "https://api.search.tinyfish.ai/"
FETCH_URL = "https://api.fetch.tinyfish.ai"
CLIENT_NAME = "PixelRAG"
USER_AGENT = "PixelRAG/tinyfish-search-demo (https://github.com/StarTrail-org/PixelRAG)"
FETCH_MAX_CHARS = 5000
MAX_QUERY_CHARS = 2000
MAX_REDIRECTS = 5


def api_key() -> str:
    """The TinyFish key from the environment; TinySearch has no keyless tier."""
    key = os.environ.get("TINYFISH_API_KEY", "").strip()
    if not key:
        raise SystemExit(
            "Set TINYFISH_API_KEY (create one at https://agent.tinyfish.ai/api-keys)."
        )
    if any(ch.isspace() or ord(ch) < 32 for ch in key):
        raise SystemExit("TINYFISH_API_KEY contains whitespace or control characters.")
    return key


def tinyfish_client(key: str) -> httpx.AsyncClient:
    """Client for TinyFish endpoints only; redirects are not followed."""
    return httpx.AsyncClient(
        headers={
            "User-Agent": USER_AGENT,
            "X-API-Key": key,
            "X-TF-Client-Name": CLIENT_NAME,
        },
        timeout=60,
        follow_redirects=False,
    )


def api_error(response: httpx.Response) -> RuntimeError:
    """Describe a failed TinyFish call by status and error code, never the key."""
    code = ""
    try:
        error = response.json().get("error")
        if isinstance(error, dict):
            code = str(error.get("code") or "")
    except (ValueError, AttributeError):
        pass
    detail = f" ({code})" if code else ""
    return RuntimeError(f"TinyFish returned HTTP {response.status_code}{detail}")


def global_address(address: str) -> bool:
    """True for a globally routable IP address, in any spelling the resolver accepts."""
    try:
        return ipaddress.ip_address(address.split("%", 1)[0]).is_global
    except ValueError:
        pass
    try:  # IPv4 shorthands such as 127.1, 2130706433 or 0x7f000001
        return ipaddress.ip_address(socket.inet_aton(address)).is_global
    except OSError:
        return False


def ip_literal(hostname: str) -> bool:
    """True if the host is an IP address in any spelling, not a DNS name."""
    try:
        ipaddress.ip_address(hostname.split("%", 1)[0])
        return True
    except ValueError:
        pass
    try:
        socket.inet_aton(hostname)
        return True
    except OSError:
        return False


def public_host(hostname: str) -> bool:
    """Reject localhost and loopback, private, link-local or reserved IP hosts."""
    hostname = hostname.rstrip(".").lower()
    if hostname == "localhost" or hostname.endswith(".localhost"):
        return False
    if ip_literal(hostname):
        return global_address(hostname)
    return True  # a DNS name: resolves_public checks where it points


async def resolve(hostname: str) -> list[str]:
    """The addresses the system resolver returns for a host."""
    infos = await asyncio.get_running_loop().getaddrinfo(
        hostname, None, type=socket.SOCK_STREAM
    )
    return [info[4][0] for info in infos]


async def resolves_public(hostname: str) -> bool:
    """A host is public only if every address it resolves to is global."""
    if not public_host(hostname):
        return False
    try:
        addresses = await resolve(hostname)
    except OSError:
        return False
    return bool(addresses) and all(global_address(a) for a in addresses)


def page_client() -> httpx.AsyncClient:
    """Plain client for checking redirects: the TinyFish key never goes to other sites."""
    return httpx.AsyncClient(headers={"User-Agent": USER_AGENT}, timeout=20)


async def public_final_url(client: httpx.AsyncClient, url: str) -> str | None:
    """Follow redirects one hop at a time, checking where each hop resolves.

    Returns the URL that answers 2xx, or None if any hop is not a public HTTP(S)
    address, the chain is too long, or the page errors or is unreachable.
    """
    for _ in range(MAX_REDIRECTS + 1):
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return None
        if parsed.username or parsed.password:
            return None
        if not await resolves_public(parsed.hostname):
            return None
        try:
            async with client.stream("GET", url) as response:
                if not response.is_redirect:
                    return url if response.is_success else None
                location = response.headers.get("location")
                url = str(response.url.join(location)) if location else ""
        except httpx.HTTPError:
            return None
        if not url:
            return None
    return None


async def public_urls(urls: list[str]) -> list[str]:
    """The final URL of each page whose whole redirect chain stays public."""
    async with page_client() as client:
        finals = [await public_final_url(client, url) for url in urls]
    return [url for url in finals if url]


def select_results(data: dict, limit: int) -> list[dict]:
    """Keep distinct public HTTP(S) pages in the server's relevance order."""
    selected, seen = [], set()
    for result in data.get("results", []):
        url = result.get("url", "")
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            continue
        if parsed.username or parsed.password or url in seen:
            continue
        if not public_host(parsed.hostname):
            continue
        seen.add(url)
        selected.append(result)
        if len(selected) == limit:
            break
    return selected


async def fetch_pages(client: httpx.AsyncClient, urls: list[str]) -> list[dict]:
    """Fetch page text as markdown with TinyFetch, one entry per requested URL."""
    pages: dict[str, dict] = {}
    allowed = []
    for url in urls:
        if await resolves_public(urlsplit(url).hostname):
            allowed.append(url)
        else:
            pages[url] = {
                "url": url,
                "error": "host does not resolve to a public address",
            }
    if allowed:
        response = await client.post(
            FETCH_URL, json={"urls": allowed, "format": "markdown"}
        )
        if response.status_code != 200:
            raise api_error(response)
        data = response.json()
        for page in data.get("results", []):
            if not isinstance(page, dict):
                continue
            text = page.get("text") or ""
            pages[page.get("url", "")] = {
                "url": page.get("url", ""),
                "final_url": page.get("final_url"),
                "title": page.get("title"),
                "text": text[:FETCH_MAX_CHARS],
            }
        for error in data.get("errors", []):
            if isinstance(error, dict):
                pages[error.get("url", "")] = {
                    "url": error.get("url", ""),
                    "error": str(error.get("error") or "fetch failed"),
                }
    return [pages.get(url, {"url": url, "error": "no fetch result"}) for url in urls]


async def search_pages(query: str, limit: int, fetch: bool) -> dict:
    """Search with TinySearch, then optionally fetch the selected pages."""
    query = query.strip()
    if not query:
        raise SystemExit("The query is empty.")
    if len(query) > MAX_QUERY_CHARS:
        raise SystemExit(
            f"TinySearch queries are limited to {MAX_QUERY_CHARS} characters."
        )
    async with tinyfish_client(api_key()) as client:
        response = await client.get(SEARCH_URL, params={"query": query})
        if response.status_code != 200:
            raise api_error(response)
        search = response.json()
        selected = select_results(search, limit)
        if not selected:
            raise RuntimeError("Search returned no usable HTTP(S) pages")
        fetched = None
        if fetch:
            fetched = await fetch_pages(client, [r["url"] for r in selected])
        return {
            "query": query,
            "selected": selected,
            "search": search.get("results", []),
            "fetch": fetched,
        }


def render_pages(results: list[dict], output: Path) -> list[str]:
    """Feed selected URLs into PixelRAG's public renderer.

    Right before the handoff, each URL's redirect chain is followed and every hop
    must resolve to public addresses; the renderer gets the final URLs.
    """
    from pixelrag_render.render import render_urls

    urls = asyncio.run(public_urls([result["url"] for result in results]))
    if not urls:
        raise RuntimeError("No selected page resolves to a public address")
    directories = render_urls(
        urls,
        output / "tiles" / uuid.uuid4().hex,
        stems=[f"page-{i:02d}" for i in range(len(urls))],
        workers=1,
        wait_network_idle=True,
    )
    tiles = [
        str(tile)
        for directory in directories
        for tile in sorted(Path(directory).glob("tile_*.jpg"))
    ]
    if not tiles:
        raise RuntimeError(
            "PixelRAG produced no screenshot tiles; check Chrome and page access"
        )
    return tiles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="What to search the web for")
    parser.add_argument(
        "--limit",
        type=int,
        choices=range(1, 6),
        default=3,
        help="Select 1 to 5 pages (default: 3)",
    )
    parser.add_argument(
        "--fetch", action="store_true", help="Also fetch page text with TinyFetch"
    )
    parser.add_argument(
        "--render", action="store_true", help="Also screenshot selected pages"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("demos/tinyfish_search/output")
    )
    args = parser.parse_args()
    result = asyncio.run(search_pages(args.query, args.limit, args.fetch))
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "results.json"
    manifest.write_text(json.dumps(result, indent=2) + "\n")
    for page in result["selected"]:
        print(f"{page.get('title') or page['url']}\n  {page['url']}")
    if args.render:
        result["tiles"] = render_pages(result["selected"], args.output)
        manifest.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Rendered {len(result['tiles'])} tiles")
    print(f"Saved {manifest}")


if __name__ == "__main__":
    main()
