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


def test_crop_saves_the_box_of_the_tile(tmp_path, monkeypatch):
    from PIL import Image

    tile = tmp_path / "tile_0000.png"
    image = Image.new("RGB", (100, 60), "white")
    image.paste((255, 0, 0), (10, 20, 40, 50))  # red block at x 10-40, y 20-50
    image.save(tile)
    output = tmp_path / "crop.png"
    monkeypatch.setattr(
        sys,
        "argv",
        ["pixelshot", "crop", str(tile), "10", "20", "40", "50", "-o", str(output)],
    )

    render.main()

    with Image.open(output) as cropped:
        assert cropped.size == (30, 30)
        assert cropped.getcolors() == [(900, (255, 0, 0))]


@pytest.mark.parametrize(
    "box",
    [
        ["40", "20", "10", "50"],  # x2 before x1
        ["-5", "20", "40", "50"],  # negative
        ["10", "20", "101", "50"],  # past the right edge of a 100x60 tile
    ],
)
def test_crop_rejects_a_box_out_of_order_or_past_the_tile(tmp_path, monkeypatch, box):
    from PIL import Image

    tile = tmp_path / "tile_0000.png"
    Image.new("RGB", (100, 60), "white").save(tile)
    output = tmp_path / "crop.png"
    monkeypatch.setattr(
        sys, "argv", ["pixelshot", "crop", str(tile), *box, "-o", str(output)]
    )

    with pytest.raises(SystemExit) as exc:
        render.main()

    assert exc.value.code == 2
    assert not output.exists()
