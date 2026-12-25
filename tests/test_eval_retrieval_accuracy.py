from pathlib import Path
from runpy import run_path

import pytest

RETRIEVAL = run_path(str(Path(__file__).parents[1] / "eval" / "lib" / "retrieval.py"))
has_retrieval_hit = RETRIEVAL["has_retrieval_hit"]


def test_url_must_match_a_whole_retrieved_page():
    york = "https://en.wikipedia.org/wiki/York"
    result = {"used_url": f"{york}shire, {york}_Minster"}
    assert not has_retrieval_hit(result, york)
    result["used_url"] += f", {york}#History"
    assert has_retrieval_hit(result, york)


def test_target_fragment_does_not_change_page_identity():
    page = "https://example.com/page"
    target = f"{page}#section"
    assert has_retrieval_hit({"used_url": page}, target)
    assert has_retrieval_hit({"retrieved_images": [{"url": f"{page}#other"}]}, target)
    assert not has_retrieval_hit({"used_url": f"{page}?revision=2"}, target)
    assert not has_retrieval_hit({}, "#section")


def test_per_image_url_and_commas_in_titles():
    url = "https://en.wikipedia.org/wiki/Paris,_Texas"
    assert has_retrieval_hit({"retrieved_images": [{"url": url}]}, url)
    assert has_retrieval_hit({"used_url": url}, url)
    assert not has_retrieval_hit({"used_url": url}, url.split(",")[0])


@pytest.mark.parametrize(
    ("example_id", "path", "expected"),
    [
        ("12", "312_fullhd_tile_0_0.png", False),
        ("12", "other_fullhd_tile_12_0.png", False),
        ("12", "dir/12_fullhd_tile_1_0.png", True),
        ("example_2", "example_2_tile_0_0.png", True),
        (0, "0_fullhd.png", True),
        (None, "1.png", False),
        ("", "1.png", False),
    ],
)
def test_fallback_matches_the_example_not_the_tile_coordinates(
    example_id, path, expected
):
    result = {"example_id": example_id, "retrieved_images": [{"path": path}]}
    assert has_retrieval_hit(result, None) is expected
