"""Exercise the TinySearch and TinyFetch calls and the PixelRAG renderer handoff."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest
import run

KEY = "fixture-key"
SEARCH = {
    "query": "Python language documentation",
    "results": [
        {
            "position": 1,
            "site_name": "docs.python.org",
            "title": "Python documentation",
            "url": "https://docs.python.org/3/",
            "snippet": "Python docs",
        },
        {"position": 2, "url": "file:///etc/passwd"},
        {"position": 3, "url": "http://169.254.169.254/latest/meta-data/"},
        {
            "position": 4,
            "title": "PEP index",
            "url": "https://peps.python.org/",
            "snippet": "PEPs",
        },
    ],
    "total_results": 4,
    "page": 0,
}


PUBLIC = "93.184.215.14"


@pytest.fixture(autouse=True)
def resolver(monkeypatch):
    """Fixture DNS: names resolve to a public address unless a test maps them."""
    answers = {}

    async def resolve(hostname):
        if hostname in answers:
            return answers[hostname]
        return [hostname] if run.ip_literal(hostname) else [PUBLIC]

    monkeypatch.setattr(run, "resolve", resolve)
    return answers


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("TINYFISH_API_KEY", KEY)


def pages(routes):
    """A page client whose responses come from {url: (status, location)}."""

    def respond(request):
        status, location = routes[str(request.url)]
        headers = {"location": location} if location else {}
        return httpx.Response(status, headers=headers)

    return lambda: httpx.AsyncClient(transport=httpx.MockTransport(respond))


def tinyfish_fixture(requests, search_status=200, fetch_errors=()):
    """Answer like TinySearch and TinyFetch, checking every request."""

    def respond(request):
        requests.append(request)
        assert request.headers["X-API-Key"] == KEY
        assert request.headers["X-TF-Client-Name"] == run.CLIENT_NAME
        assert request.headers["User-Agent"] == run.USER_AGENT
        if request.url.host == "api.search.tinyfish.ai":
            assert request.method == "GET"
            assert request.url.params["query"] == "Python language documentation"
            if search_status != 200:
                return httpx.Response(
                    search_status,
                    json={
                        "error": {
                            "code": "INVALID_API_KEY",
                            "message": "Invalid or expired API key",
                        }
                    },
                )
            return httpx.Response(200, json=SEARCH)
        assert str(request.url) == run.FETCH_URL
        assert request.method == "POST"
        body = json.loads(request.content)
        assert body["format"] == "markdown"
        results, errors = [], []
        for url in body["urls"]:
            if url in fetch_errors:
                errors.append({"url": url, "error": "page_not_found", "status": 404})
            else:
                results.append(
                    {
                        "url": url,
                        "final_url": url,
                        "title": "Page",
                        "text": "Welcome to Python " + "x" * 6000,
                    }
                )
        return httpx.Response(200, json={"results": results, "errors": errors})

    return respond


def run_search(monkeypatch, fetch=True, **fixture):
    requests = []
    client_type = httpx.AsyncClient
    respond = tinyfish_fixture(requests, **fixture)

    def client(**kwargs):
        return client_type(transport=httpx.MockTransport(respond), **kwargs)

    monkeypatch.setattr(run.httpx, "AsyncClient", client)
    data = asyncio.run(run.search_pages(" Python language documentation ", 2, fetch))
    return data, requests


def test_search_and_fetch(monkeypatch):
    data, requests = run_search(monkeypatch)
    urls = ["https://docs.python.org/3/", "https://peps.python.org/"]
    assert [page["url"] for page in data["selected"]] == urls
    assert data["selected"][0]["snippet"] == "Python docs"
    assert data["search"] == SEARCH["results"]
    assert [page["url"] for page in data["fetch"]] == urls
    assert data["fetch"][0]["text"].startswith("Welcome to Python")
    assert len(data["fetch"][0]["text"]) == len("Welcome to Python ") + 6000
    assert data["fetch"][0]["truncated"] is False
    assert len(requests) == 2
    assert json.loads(requests[1].content)["urls"] == urls


def test_search_only_makes_one_call(monkeypatch):
    data, requests = run_search(monkeypatch, fetch=False)
    assert data["fetch"] is None
    assert len(requests) == 1


def test_failed_fetch_keeps_search_results(monkeypatch):
    data, _ = run_search(monkeypatch, fetch_errors=("https://peps.python.org/",))
    assert data["fetch"][0]["text"].startswith("Welcome")
    assert data["fetch"][1] == {
        "url": "https://peps.python.org/",
        "error": "page_not_found",
    }


def test_private_dns_answer_is_not_fetched(monkeypatch, resolver):
    resolver["docs.python.org"] = ["127.0.0.1"]
    data, requests = run_search(monkeypatch)
    assert "public address" in data["fetch"][0]["error"]
    assert json.loads(requests[1].content)["urls"] == ["https://peps.python.org/"]


def test_api_error_names_status_not_key(monkeypatch):
    with pytest.raises(RuntimeError) as error:
        run_search(monkeypatch, search_status=401)
    assert "401" in str(error.value) and "INVALID_API_KEY" in str(error.value)
    assert KEY not in str(error.value)


def test_key_and_query_checks(monkeypatch):
    monkeypatch.delenv("TINYFISH_API_KEY")
    with pytest.raises(SystemExit, match="TINYFISH_API_KEY"):
        run.api_key()
    monkeypatch.setenv("TINYFISH_API_KEY", "bad key-value")
    with pytest.raises(SystemExit) as error:
        run.api_key()
    assert "bad key" not in str(error.value)
    monkeypatch.setenv("TINYFISH_API_KEY", KEY)
    with pytest.raises(SystemExit, match="2000"):
        asyncio.run(run.search_pages("x" * 2001, 1, False))
    with pytest.raises(SystemExit, match="empty"):
        asyncio.run(run.search_pages("   ", 1, False))


def test_tinyfish_client_does_not_follow_redirects():
    client = run.tinyfish_client(KEY)
    assert client.follow_redirects is False
    asyncio.run(client.aclose())


def test_selection():
    assert run.select_results(
        {
            "results": [
                {"url": "file:///tmp/example"},
                {"url": "https://user:secret@example.org/"},
                {"url": "http://localhost:8000/"},
                {"url": "http://127.0.0.1/"},
                {"url": "http://10.0.0.5/admin"},
                {"url": "http://169.254.169.254/latest/meta-data/"},
                {"url": "http://[::1]/"},
                {"url": "https://example.org/"},
                {"url": "https://example.org/"},
                {"url": "https://93.184.215.14/"},
                {"url": "https://example.net/"},
            ]
        },
        2,
    ) == [{"url": "https://example.org/"}, {"url": "https://93.184.215.14/"}]


@pytest.mark.parametrize(
    "host", ["127.1", "2130706433", "0x7f000001", "0177.0.0.1", "10.1", "::1"]
)
def test_alternate_ip_spellings_are_rejected(host):
    assert not run.public_host(host)
    assert run.select_results({"results": [{"url": f"http://{host}/"}]}, 1) == []


def test_private_dns_answers_are_rejected(resolver):
    resolver["intranet.example"] = ["10.0.0.7"]
    resolver["mixed.example"] = [PUBLIC, "127.0.0.1"]
    resolver["empty.example"] = []
    assert asyncio.run(run.resolves_public("example.org"))
    for host in ["intranet.example", "mixed.example", "empty.example", "127.1"]:
        assert not asyncio.run(run.resolves_public(host)), host


def test_redirects_are_checked_hop_by_hop(monkeypatch, resolver):
    resolver["internal.example"] = ["192.168.1.10"]
    routes = {
        "https://a.example/": (301, "https://b.example/next"),
        "https://b.example/next": (302, "/final"),
        "https://b.example/final": (200, None),
        "https://c.example/": (302, "http://127.1/admin"),
        "https://d.example/": (307, "http://internal.example/"),
        "https://loop.example/": (302, "https://loop.example/"),
        "https://blocked.example/": (403, None),
    }
    monkeypatch.setattr(run, "page_client", pages(routes))
    urls = [
        "https://a.example/",
        "https://c.example/",
        "https://d.example/",
        "https://loop.example/",
        "https://blocked.example/",
    ]

    async def finals():
        async with run.page_client() as client:
            return [await run.public_final_url(client, url) for url in urls]

    assert asyncio.run(finals()) == ["https://b.example/final", None, None, None, None]


def test_render_refuses_when_nothing_is_public(monkeypatch, tmp_path):
    from pixelrag_render import render

    routes = {"https://c.example/": (302, "http://0x7f000001/")}
    monkeypatch.setattr(run, "page_client", pages(routes))
    monkeypatch.setattr(render, "render_urls", lambda *a, **k: pytest.fail("rendered"))
    records = run.render_pages([{"url": "https://c.example/"}], tmp_path)
    assert records == [
        {"url": "https://c.example/", "error": "not reachable at a public address"}
    ]
    assert "public address" in run.render_failure(records)


def test_public_renderer_handoff(monkeypatch, tmp_path):
    from pixelrag_render import render

    routes = {
        "https://docs.python.org/3/": (200, None),
        "https://blocked.example/": (403, None),
        "https://peps.python.org/": (301, "https://peps.python.org/index"),
        "https://peps.python.org/index": (200, None),
    }
    monkeypatch.setattr(run, "page_client", pages(routes))

    captures = []

    def render_urls(urls, output, **kwargs):
        assert urls == ["https://docs.python.org/3/", "https://peps.python.org/index"]
        assert output.parent == tmp_path / "tiles"
        assert output not in captures
        captures.append(output)
        # Stems keep each page's position, so page-02 is still result three.
        assert kwargs == {
            "stems": ["page-00", "page-02"],
            "workers": 1,
            "wait_network_idle": True,
        }
        directories = []
        for stem in kwargs["stems"]:
            directory = Path(output) / f"{stem}.png.tiles"
            directory.mkdir(parents=True)
            (directory / "tile_0000.jpg").write_bytes(b"fixture")
            directories.append(directory)
        return directories

    monkeypatch.setattr(render, "render_urls", render_urls)
    selected = [
        {"url": "https://docs.python.org/3/"},
        {"url": "https://blocked.example/"},
        {"url": "https://peps.python.org/"},
    ]
    records = run.render_pages(selected, tmp_path)
    assert [r["url"] for r in records] == [s["url"] for s in selected]
    assert records[1] == {
        "url": "https://blocked.example/",
        "error": "not reachable at a public address",
    }
    assert records[2]["final_url"] == "https://peps.python.org/index"
    assert all(Path(t).is_file() for r in (records[0], records[2]) for t in r["tiles"])
    assert "page-02" in records[2]["tiles"][0]
    # A prior longer page must not add stale tiles to a later capture's manifest.
    (Path(records[0]["tiles"][0]).parent / "tile_0001.jpg").write_bytes(b"old")
    again = run.render_pages(selected, tmp_path)
    assert len(again[0]["tiles"]) == 1 and again[0]["tiles"] != records[0]["tiles"]

    monkeypatch.setattr(render, "render_urls", lambda *args, **kwargs: [])
    records = run.render_pages(selected, tmp_path)
    assert all(not r.get("tiles") for r in records)
    assert "no screenshot tiles" in run.render_failure(records)
    assert run.render_failure(again) is None


def test_page_requests_carry_no_tinyfish_headers(monkeypatch):
    seen = []

    def respond(request):
        seen.append(request)
        return httpx.Response(200)

    client_type = httpx.AsyncClient
    monkeypatch.setattr(
        run.httpx,
        "AsyncClient",
        lambda **kw: client_type(transport=httpx.MockTransport(respond), **kw),
    )

    async def check():
        async with run.page_client() as client:
            return await run.public_final_url(client, "https://example.org/")

    assert asyncio.run(check()) == "https://example.org/"
    assert "X-API-Key" not in seen[0].headers
    assert "X-TF-Client-Name" not in seen[0].headers


def test_pair_pages_lines_up_text_and_tiles():
    result = {
        "selected": [
            {"url": "https://a.example/", "title": "A", "snippet": "a"},
            {"url": "https://b.example/", "title": "B", "snippet": "b"},
        ],
        "fetch": [
            {"url": "https://a.example/", "text": "alpha"},
            {"url": "https://b.example/", "error": "page_not_found"},
        ],
        "renders": [
            {"url": "https://a.example/", "tiles": ["t0.jpg"]},
            {"url": "https://b.example/", "error": "not reachable at a public address"},
        ],
    }
    assert run.pair_pages(result) == [
        {
            "url": "https://a.example/",
            "title": "A",
            "snippet": "a",
            "text": "alpha",
            "tiles": ["t0.jpg"],
        },
        {
            "url": "https://b.example/",
            "title": "B",
            "snippet": "b",
            "text": None,
            "fetch_error": "page_not_found",
            "tiles": [],
            "render_error": "not reachable at a public address",
        },
    ]
    assert run.pair_pages({"selected": result["selected"], "fetch": None})[0] == {
        "url": "https://a.example/",
        "title": "A",
        "snippet": "a",
    }


def test_fetch_outage_keeps_search_results(monkeypatch):
    requests = []
    client_type = httpx.AsyncClient
    respond = tinyfish_fixture(requests)

    def outage(request):
        if request.url.host == "api.fetch.tinyfish.ai":
            return httpx.Response(429, json={"error": {"code": "RATE_LIMITED"}})
        return respond(request)

    monkeypatch.setattr(
        run.httpx,
        "AsyncClient",
        lambda **kw: client_type(transport=httpx.MockTransport(outage), **kw),
    )
    data = asyncio.run(run.search_pages("Python language documentation", 2, True))
    assert len(data["selected"]) == 2
    assert all("429" in page["error"] for page in data["fetch"])


@pytest.mark.parametrize(
    "host", ["224.0.0.1", "[64:ff9b::7f00:1]", "[64:ff9b::a9fe:a9fe]"]
)
def test_multicast_and_nat64_are_not_public(host):
    assert run.select_results({"results": [{"url": f"http://{host}/"}]}, 1) == []


def test_long_pages_are_marked_truncated(monkeypatch):
    monkeypatch.setattr(run, "FETCH_MAX_CHARS", 100)
    data, _ = run_search(monkeypatch)
    page = data["fetch"][0]
    assert len(page["text"]) == 100
    assert page["truncated"] is True and page["text_chars"] > 100


def test_uncaptured_page_gets_an_error_not_a_neighbours_tiles(monkeypatch, tmp_path):
    from pixelrag_render import render

    routes = {"https://a.example/": (200, None), "https://b.example/": (200, None)}
    monkeypatch.setattr(run, "page_client", pages(routes))

    def render_urls(urls, output, **kwargs):
        directory = Path(output) / "page-01.png.tiles"  # page-00 failed to capture
        directory.mkdir(parents=True)
        (directory / "tile_0000.jpg").write_bytes(b"fixture")
        return [directory]

    monkeypatch.setattr(render, "render_urls", render_urls)
    records = run.render_pages(
        [{"url": "https://a.example/"}, {"url": "https://b.example/"}], tmp_path
    )
    assert records[0]["tiles"] == [] and "could not capture" in records[0]["error"]
    assert "page-01" in records[1]["tiles"][0]


@pytest.mark.parametrize("body", [{"results": None, "errors": None}, ["not", "a dict"]])
def test_odd_fetch_bodies_keep_search_results(monkeypatch, body):
    requests = []
    client_type = httpx.AsyncClient
    respond = tinyfish_fixture(requests)

    def odd(request):
        if request.url.host == "api.fetch.tinyfish.ai":
            return httpx.Response(200, json=body)
        return respond(request)

    monkeypatch.setattr(
        run.httpx,
        "AsyncClient",
        lambda **kw: client_type(transport=httpx.MockTransport(odd), **kw),
    )
    data = asyncio.run(run.search_pages("Python language documentation", 2, True))
    assert len(data["selected"]) == 2
    assert all("error" in page for page in data["fetch"])


def test_malformed_results_are_skipped():
    assert run.select_results({"results": None}, 1) == []
    data = {
        "results": [
            "not a dict",
            {"url": None},
            {"url": "http://[bad/"},
            {"url": "http://a..b/"},
            {"url": "https://example.org:abc/"},
            {"url": "http://exa\x00mple.com/"},
            {"url": "https://ok.example/"},
        ]
    }
    assert run.select_results(data, 3) == [{"url": "https://ok.example/"}]
