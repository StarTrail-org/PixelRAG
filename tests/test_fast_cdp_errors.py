"""Regression tests for CDP capture error handling in fast_cdp._run_render."""

from __future__ import annotations

import asyncio
import json
import multiprocessing
from pathlib import Path
from typing import Any

import pytest
from pixelrag_render.backends import fast_cdp


class _FakeProc:
    def terminate(self) -> None:
        pass

    def kill(self) -> None:
        pass

    def wait(self, timeout: float | None = None) -> int:
        return 0


class _FakeWebSocket:
    """In-memory JSON-RPC 2.0 transport exercising fast_cdp._Conn end to end."""

    def __init__(self, *, page_height: int, on_capture: Any) -> None:
        self._page_height = page_height
        self._on_capture = on_capture
        self._capture_index = 0
        self._incoming: asyncio.Queue[str] = asyncio.Queue()
        self._closed = False

    async def send(self, payload: str) -> None:
        req = json.loads(payload)
        req_id = req["id"]
        method = req["method"]
        params = req.get("params", {})

        if method == "Page.getFrameTree":
            await self._incoming.put(
                json.dumps(
                    {"id": req_id, "result": {"frameTree": {"frame": {"id": "F1"}}}}
                )
            )
        elif method == "Page.navigate":
            await self._incoming.put(
                json.dumps({"id": req_id, "result": {"frameId": "F1"}})
            )
            await self._incoming.put(
                json.dumps(
                    {"method": "Page.frameStoppedLoading", "params": {"frameId": "F1"}}
                )
            )
        elif method == "Runtime.evaluate":
            await self._incoming.put(
                json.dumps(
                    {
                        "id": req_id,
                        "result": {
                            "result": {"type": "number", "value": self._page_height}
                        },
                    }
                )
            )
        elif method == "Page.captureScreenshot":
            idx = self._capture_index
            self._capture_index += 1
            reply = self._on_capture(idx, req_id, params)
            if reply is not None:
                await self._incoming.put(json.dumps(reply))
        else:
            await self._incoming.put(json.dumps({"id": req_id, "result": {}}))

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        if self._closed and self._incoming.empty():
            raise StopAsyncIteration
        msg = await self._incoming.get()
        if msg == "__CLOSE__":
            raise StopAsyncIteration
        return msg

    async def close(self) -> None:
        self._closed = True
        await self._incoming.put("__CLOSE__")


class _FakeAsyncResult:
    def __init__(self, value: Any = None, error: Exception | None = None) -> None:
        self._value = value
        self._error = error

    def get(self, timeout: float | None = None) -> Any:
        if self._error is not None:
            raise self._error
        return self._value


class _FakePool:
    def __init__(self, submitted: list[tuple[Any, ...]]) -> None:
        self._submitted = submitted

    def map(self, func: Any, iterable: Any) -> list[Any]:
        return [func(x) for x in iterable]

    def apply_async(self, func: Any, args: tuple[Any, ...]) -> _FakeAsyncResult:
        self._submitted.append(args)
        try:
            # Verify the expected raw file exists (mirrors real compress_tile).
            raw_path = Path(args[0])
            if not raw_path.exists():
                raise FileNotFoundError(str(raw_path))
            return _FakeAsyncResult(args[1])
        except Exception as exc:
            return _FakeAsyncResult(error=exc)

    def close(self) -> None:
        pass

    def join(self) -> None:
        pass


class _FakeMPContext:
    def __init__(self, submitted: list[tuple[Any, ...]]) -> None:
        self._submitted = submitted

    def Pool(self, **kwargs: Any) -> _FakePool:
        return _FakePool(self._submitted)


def _run_fake_render(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    page_height: int,
    on_capture: Any,
) -> tuple[dict[str, Any], dict[str, Any], list[tuple[Any, ...]]]:
    submitted: list[tuple[Any, ...]] = []
    out_dir = tmp_path / "out"
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    async def fake_launch_chrome(chrome_path: str, port: int):
        ws = _FakeWebSocket(page_height=page_height, on_capture=on_capture)
        profile = tmp_path / f"profile_{port}"
        profile.mkdir(exist_ok=True)
        return ws, _FakeProc(), str(profile)

    monkeypatch.setattr(fast_cdp, "_launch_chrome", fake_launch_chrome)
    monkeypatch.setattr(fast_cdp, "_raw_scratch_dir", lambda: raw_dir)
    monkeypatch.setattr(
        multiprocessing,
        "get_context",
        lambda method: _FakeMPContext(submitted),
    )

    articles = [{"path": "0.png", "file": "https://example.com/page"}]
    result = asyncio.run(
        fast_cdp._run_render(
            articles=articles,
            output_dir=out_dir,
            chrome_path="fake-chrome",
            n_workers=1,
            n_compressors=1,
            tile_height=1000,
            jpeg_quality=85,
        )
    )
    manifest = json.loads((out_dir / "0.png.tiles" / "tiles.json").read_text())
    return result, manifest, submitted


def test_top_level_cdp_error_skips_tile_and_marks_manifest_incomplete(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def on_capture(idx: int, req_id: int, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": req_id,
            "error": {"code": -32000, "message": "Unable to capture screenshot"},
        }

    result, manifest, submitted = _run_fake_render(
        monkeypatch, tmp_path, page_height=800, on_capture=on_capture
    )

    assert submitted == []
    assert result["total_tiles"] == 0
    assert result["errors"] == 1
    assert manifest["tiles"] == []
    assert manifest["complete"] is False


def test_partial_cdp_error_in_multitile_page_marks_manifest_incomplete(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def on_capture(idx: int, req_id: int, params: dict[str, Any]) -> dict[str, Any]:
        if idx == 0:
            Path(params["rawFilePath"]).write_bytes(b"fake-raw")
            return {"id": req_id, "result": {}}
        return {
            "id": req_id,
            "error": {"code": -32000, "message": "Tile 1 capture failed"},
        }

    result, manifest, submitted = _run_fake_render(
        monkeypatch, tmp_path, page_height=1500, on_capture=on_capture
    )

    assert len(submitted) == 1
    assert result["total_tiles"] == 1
    assert result["errors"] == 1
    assert manifest["tiles"] == ["tile_0000.jpg"]
    assert manifest["complete"] is False


def test_single_tile_capture_exception_does_not_raise_unbound_shot_ms(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    orig_cdp = fast_cdp._Conn.cdp

    async def failing_capture_cdp(
        self: Any, method: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if method == "Page.captureScreenshot":
            raise TimeoutError("capture timed out")
        return await orig_cdp(self, method, params)

    monkeypatch.setattr(fast_cdp._Conn, "cdp", failing_capture_cdp)

    result, manifest, submitted = _run_fake_render(
        monkeypatch, tmp_path, page_height=800, on_capture=lambda *_: None
    )

    assert submitted == []
    assert result["total_tiles"] == 0
    # Must count the capture error once, not a second time from UnboundLocalError on shot_ms.
    assert result["errors"] == 1
    assert manifest["tiles"] == []
    assert manifest["complete"] is False
