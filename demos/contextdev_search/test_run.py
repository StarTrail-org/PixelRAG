"""Exercise a mocked web search through the real PixelRAG PDF tile writer."""

import json
import shutil
import sys
from datetime import date

import httpx
import pytest
import run
from PIL import Image

REPORT = {
    "url": "https://data.example.org/report.pdf",
    "title": "Water quality",
    "published_at": "2026-09-10T00:00:00Z",
}


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("CONTEXT_DEV_API_KEY", "fixture-key")
    requests, responses = [], []

    def handle(request):
        requests.append(request)
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kw: client(transport=httpx.MockTransport(handle), **kw),
    )
    return requests, responses


def test_search_once(server, monkeypatch, tmp_path):
    requests, responses = server
    rows = [
        None,
        dict(REPORT, url="file:///tmp/report.pdf"),
        dict(REPORT, url="https://otherexample.org/a.pdf"),
        dict(REPORT, url="https://user@example.org/a.pdf"),
        dict(REPORT, url="https://example.org/index.html"),
        dict(REPORT, url="https://example.org:bad/a.pdf"),
        dict(REPORT, published_at=None),
        dict(REPORT, published_at="2026-09-01T00:10:00+02:00"),
        REPORT,
        REPORT,
    ]
    responses.append(httpx.Response(200, json={"results": rows, "next_cursor": None}))
    args = [
        "run.py",
        "--output",
        str(tmp_path),
        "search",
        "water inurl:pdf",
        "--domain",
        "example.org",
        "--language",
        "en",
        "--since",
        "2026-09-01",
    ]
    monkeypatch.setattr(sys, "argv", args)
    run.main()
    assert json.loads((tmp_path / "results.json").read_text()) == [REPORT]
    with pytest.raises(SystemExit):
        run.main()
    (request,) = requests
    assert request.method == "POST"
    assert str(request.url) == "https://api.context.dev/v1/search"
    assert request.headers["authorization"] == "Bearer fixture-key"
    assert request.headers["user-agent"] == run.USER_AGENT
    assert json.loads(request.content) == {
        "query": "water inurl:pdf",
        "index": {
            "id": "web",
            "includeDomains": ["example.org"],
            "languages": ["en"],
            "date": {"from": "2026-09-01"},
        },
        "limit": 10,
    }


@pytest.mark.parametrize("key", [None, " ", "bad\nkey"])
def test_key_required_before_request(server, key, monkeypatch):
    if key is None:
        monkeypatch.delenv("CONTEXT_DEV_API_KEY")
    else:
        monkeypatch.setenv("CONTEXT_DEV_API_KEY", key)
    with pytest.raises(ValueError, match="CONTEXT_DEV_API_KEY"):
        run.discover("water", "example.org", "en", date(2026, 9, 1))
    assert not server[0]


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(307, headers={"location": "https://redirect.invalid/"}),
        httpx.Response(401, text="fixture-key"),
        httpx.Response(402, text="fixture-key"),
        httpx.Response(429),
        httpx.Response(200, text="fixture-key"),
        httpx.Response(200, json={"results": {}}),
        httpx.Response(200, json={"results": []}),
        httpx.Response(200, json={"results": [dict(REPORT, title="fixture-key")]}),
        httpx.ReadTimeout("fixture-key"),
    ],
)
def test_errors_do_not_retry_or_echo_credentials(server, response):
    server[1].append(response)
    with pytest.raises((RuntimeError, TypeError)) as error:
        run.discover("water", "example.org", "en", date(2026, 9, 1))
    assert "fixture-key" not in str(error.value)
    assert len(server[0]) == 1


def test_render_reviewed_page(server, tmp_path, monkeypatch):
    monkeypatch.delenv("CONTEXT_DEV_API_KEY")
    (tmp_path / "results.json").write_text(json.dumps([REPORT]))
    pdf = tmp_path / "report.pdf"
    pdf.touch()

    def rasterize(**kwargs):
        assert kwargs["pdf_path"] == str(pdf.resolve())
        assert kwargs["first_page"] == kwargs["last_page"] == 2
        return [Image.new("RGB", (30, 40), "blue")]

    monkeypatch.setattr("pdf2image.convert_from_path", rasterize)
    with pytest.raises(ValueError, match="Choose"):
        run.render(tmp_path, "https://different.example.org/report.pdf", pdf, 2)
    tile = run.render(tmp_path, REPORT["url"], pdf, 2)
    assert tile.name == "tile_0001.jpg"
    assert Image.open(tile).size == (30, 40)
    source = json.loads((tile.parent / "source.json").read_text())
    assert source == REPORT
    assert not json.loads((tile.parent / "tiles.json").read_text())["complete"]
    assert (
        json.loads((tile.parent / "chunks.json").read_text())["chunks"][0]["tile_index"]
        == 1
    )
    assert not server[0]
    with pytest.raises(ValueError, match="already exists"):
        run.render(tmp_path, REPORT["url"], pdf, 2)


@pytest.mark.skipif(
    not (shutil.which("pdftoppm") and shutil.which("pdfinfo")),
    reason="Poppler not on PATH",
)
def test_real_pdf_page(tmp_path):
    (tmp_path / "results.json").write_text(json.dumps([REPORT]))
    pdf = tmp_path / "report.pdf"
    red, blue = (Image.new("RGB", (72, 72), color) for color in ("red", "blue"))
    red.save(pdf, save_all=True, append_images=[blue])
    tile = run.render(tmp_path, REPORT["url"], pdf, 2)
    assert Image.open(tile).getpixel((20, 20))[2] > 240
    with pytest.raises(RuntimeError, match="No tile"):
        run.render(tmp_path, REPORT["url"], pdf, 3)
    assert not (tmp_path / "report-1-page-3.png.tiles").exists()
    pdf.write_text("<html />")
    with pytest.raises(RuntimeError, match="Could not render"):
        run.render(tmp_path, REPORT["url"], pdf, 1)
    assert not (tmp_path / "report-1-page-1.png.tiles").exists()
