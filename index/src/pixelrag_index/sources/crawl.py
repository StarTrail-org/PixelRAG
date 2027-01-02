"""Crawl source — discover and index all pages on a website.

Starts from a URL, follows same-domain links up to a configurable depth/limit,
and yields each discovered page as a Document for the index pipeline.

Usage in pixelrag.yaml:
    source:
      type: crawl
      start_url: https://example.com/
      max_pages: 50          # stop after N pages (default: 100)
      max_depth: 3           # max link-following depth (default: 3)
      stay_on_domain: true   # don't follow external links (default: true)
      exclude_patterns:      # skip URLs matching these (optional)
        - /admin/
        - /login
"""

import html
import logging
import re
from collections import deque
from typing import Iterator
from urllib.parse import urljoin, urlparse, urlsplit, urlunsplit

from .base import Document, Source

logger = logging.getLogger(__name__)


def _safe_url(url: str) -> str:
    """scheme://host/path only — no userinfo, query or fragment.

    Crawl URLs come from hrefs on crawled pages and from start_url, so they can
    carry basic-auth credentials or a signed query. Build logs outlive the run
    and are commonly shared, so the host and path are all a failure may report.
    """
    try:
        parts = urlsplit(url)
    except ValueError:
        return "<unparseable url>"
    # rpartition rather than .port/.hostname: both parse the port and raise on
    # a malformed one, which is one of the failures being reported here.
    host = parts.netloc.rpartition("@")[2]
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def _safe_cause(error: Exception, url: str) -> str:
    """str(error) with anything secret from url taken out of it.

    urllib puts the URL it was given into some of these messages verbatim —
    ``unknown url type: 'example.com?token=...'``, ``nonnumeric port:
    'pw@host'`` — so redacting only the logged URL would still leak.
    """
    text = str(error)
    try:
        parts = urlsplit(url)
        secrets = (parts.password, parts.username, parts.query, parts.fragment)
    except ValueError:
        return "<error message withheld: url could not be parsed to redact it>"
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***")
    return text


def _fetch_links(url: str, timeout: int = 10) -> tuple[str, list[str]]:
    """Fetch a page; return its final URL and its href links as absolute URLs.

    The links are [] both for a page with no links and for a page that could not
    be read, so the failure is logged here — it is the only place that knows the
    cause. Not raised: the renderer is Chrome, not urllib, so a page urllib is
    refused (403 on the User-Agent below, say) may still render and be worth
    indexing. Only link discovery is lost, and the crawl stays useful.
    """
    import urllib.request

    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "PixelRAG-Crawler/1.0"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            # Relative links are relative to the page's final URL, as in a browser.
            # A crawled "/docs" is usually redirected to "/docs/", which changes
            # what "intro.html" points to.
            base = resp.geturl()
    except Exception as e:
        # Unresolvable host, refused connection, TLS failure, timeout, HTTP
        # error, a start_url with no scheme ("unknown url type"): without this
        # an unreachable site is indistinguishable from a one-page site.
        logger.warning(
            "Could not read links from %s: %s", _safe_url(url), _safe_cause(e, url)
        )
        return url, []

    # Simple regex link extraction (no dependency on bs4/lxml)
    hrefs = re.findall(r'href=["\']([^"\']+)["\']', body)
    # href is HTML, so "&" is written "&amp;" (or "&#38;") — that is the correct
    # spelling in an attribute, not an oddity. Left encoded, "?a=1&amp;b=2" asks
    # the server for a parameter named "amp;b", and a numeric entity is worse:
    # _normalize reads the "#" of "&#38;" as the fragment delimiter and
    # truncates the URL there, dropping a query parameter outright.
    return base, [urljoin(base, html.unescape(href)) for href in hrefs]


class CrawlSource(Source):
    """Crawl a website starting from a URL, discovering pages via links."""

    def __init__(
        self,
        start_url: str,
        max_pages: int = 100,
        max_depth: int = 3,
        stay_on_domain: bool = True,
        exclude_patterns: list[str] | None = None,
        **kwargs,
    ):
        self.start_url = start_url.rstrip("/")
        self.max_pages = max_pages
        self.max_depth = max_depth
        self.stay_on_domain = stay_on_domain
        self.exclude_patterns = exclude_patterns or []
        self.domain = urlparse(start_url).netloc

        self._pages: list[str] = []
        self._crawl()

    def _should_skip(self, url: str) -> bool:
        """Check if URL should be excluded."""
        for pattern in self.exclude_patterns:
            if pattern in url:
                return True
        # Skip non-HTML resources
        path = urlparse(url).path.lower()
        skip_exts = (
            ".png",
            ".jpg",
            ".jpeg",
            ".gif",
            ".svg",
            ".pdf",
            ".css",
            ".js",
            ".ico",
            ".woff",
            ".woff2",
            ".mp4",
            ".zip",
        )
        if any(path.endswith(ext) for ext in skip_exts):
            return True
        # Skip common non-content paths
        skip_paths = (
            "/feed",
            "/wp-json",
            "/xmlrpc",
            "/wp-admin",
            "/wp-login",
            "/wp-content",
            "/trackback",
            "/comments/feed",
        )
        if any(s in url for s in skip_paths):
            return True
        # Skip query-heavy URLs (likely API/dynamic)
        if url.count("?") > 0 and url.count("=") > 2:
            return True
        # Skip fragments
        if "#" in url:
            url = url.split("#")[0]
        return False

    def _normalize(self, url: str) -> str:
        """Normalize URL: strip fragment, trailing slash."""
        url = url.split("#")[0]
        url = url.rstrip("/")
        return url

    def _crawl(self):
        """BFS crawl from start_url."""
        visited: set[str] = set()
        queue: deque[tuple[str, int]] = deque([(self.start_url, 0)])
        visited.add(self._normalize(self.start_url))
        hosts = {self.domain}

        while queue and len(self._pages) < self.max_pages:
            url, depth = queue.popleft()
            self._pages.append(url)

            if depth >= self.max_depth:
                continue

            final_url, links = _fetch_links(url)
            # The page is already in the crawl under the URL that was requested.
            visited.add(self._normalize(final_url))
            if depth == 0:
                # example.com may redirect to www.example.com, and the links on
                # the page then carry that host. Only the start URL can add one:
                # a page further in may redirect off the site.
                hosts.add(urlparse(final_url).netloc)
            for href in links:
                # Resolve relative URLs
                full_url = urljoin(url, href)
                normalized = self._normalize(full_url)

                # Filter
                if normalized in visited:
                    continue
                if self.stay_on_domain and urlparse(normalized).netloc not in hosts:
                    continue
                if self._should_skip(normalized):
                    continue
                # Only http/https
                if not normalized.startswith(("http://", "https://")):
                    continue

                visited.add(normalized)
                queue.append((normalized, depth + 1))

        logger.info(
            "Crawled %s: discovered %d pages (max_pages=%d, max_depth=%d)",
            self.domain,
            len(self._pages),
            self.max_pages,
            self.max_depth,
        )

    def __iter__(self) -> Iterator[Document]:
        for i, url in enumerate(self._pages):
            slug = urlparse(url).path.strip("/").replace("/", "_") or "index"
            yield Document(
                id=f"crawl_{i:04d}_{slug}",
                url=url,
                metadata={"type": "web", "depth": 0},
            )

    def __len__(self) -> int:
        return len(self._pages)
