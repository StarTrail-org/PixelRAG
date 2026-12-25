import pytest
from pixelrag_render.backends.cdp import _derive_stems


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        (
            ["docs", "docs?print=1", "docs_1"],
            ["example.com_docs", "example.com_docs_1", "example.com_docs_1_1"],
        ),
        (
            ["docs", "docs_1", "docs?print=1"],
            ["example.com_docs", "example.com_docs_1", "example.com_docs_2"],
        ),
        (
            ["docs", "docs", "docs"],
            ["example.com_docs", "example.com_docs_1", "example.com_docs_2"],
        ),
    ],
)
def test_derive_stems_assigns_unique_names(paths, expected):
    urls = [f"https://example.com/{path}" for path in paths]

    assert _derive_stems(urls, None) == expected
