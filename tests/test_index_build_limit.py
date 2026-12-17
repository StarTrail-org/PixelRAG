"""Invalid document limits must fail before reading sources or deleting output."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "index" / "src"))
from pixelrag_index import pipelines


@pytest.mark.parametrize("limit", [0, -1])
def test_invalid_limit_does_not_open_source_or_force_delete(
    tmp_path, monkeypatch, limit
):
    output = tmp_path / "index"
    tiles = output / "tiles"
    tiles.mkdir(parents=True)
    sentinel = tiles / "existing.png"
    sentinel.write_bytes(b"existing")

    def unexpected_source(*args, **kwargs):
        pytest.fail("source must not be opened for an invalid limit")

    monkeypatch.setattr(pipelines, "make_source", unexpected_source)
    with pytest.raises(ValueError, match="limit must be a positive integer"):
        pipelines.build({"output": str(output)}, limit=limit, force=True)
    assert sentinel.read_bytes() == b"existing"


@pytest.mark.parametrize("limit", ["0", "-1"])
def test_cli_rejects_invalid_limit_before_loading_config(monkeypatch, capsys, limit):
    monkeypatch.setattr(sys, "argv", ["pixelrag-index", "build", "--limit", limit])
    monkeypatch.setattr(
        pipelines, "load_config", lambda *a: pytest.fail("unexpected config load")
    )
    with pytest.raises(SystemExit) as error:
        pipelines.main()
    assert error.value.code == 2
    assert "--limit must be a positive integer" in capsys.readouterr().err
