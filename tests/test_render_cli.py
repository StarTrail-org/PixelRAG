import sys

import pytest
from pixelrag_render import render


@pytest.mark.parametrize("from_list", [False, True])
def test_cli_accepts_a_url_ending_in_txt(tmp_path, monkeypatch, from_list):
    url = "http://127.0.0.1:8000/report.txt"
    output = tmp_path / "tiles"
    input_path = tmp_path / "urls.txt"
    input_path.write_text(url + "\n", encoding="utf-8")
    received = []

    def render_urls(urls, output_dir, **_kwargs):
        assert output_dir == output
        received.extend(urls)
        return [output / "report.png.tiles"]

    monkeypatch.setattr(render, "render_urls", render_urls)
    monkeypatch.setattr(
        sys,
        "argv",
        ["pixelshot", str(input_path) if from_list else url, "-o", str(output)],
    )

    render.main()

    assert received == [url]
