import asyncio
import json
from contextlib import asynccontextmanager

import pytest
import websockets
from pixelrag_render.backends.fast_cdp import _Conn
from pixelrag_render.strategies.connection import WebsocketConnection
from websockets.exceptions import ConnectionClosedOK

pytestmark = pytest.mark.parametrize("connection_cls", [_Conn, WebsocketConnection])


@asynccontextmanager
async def _connection(connection_cls):
    peer = asyncio.get_running_loop().create_future()

    async def accept(ws):
        peer.set_result(ws)
        await ws.wait_closed()

    async with websockets.serve(accept, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        url = f"ws://127.0.0.1:{port}"
        async with websockets.connect(url, proxy=None) as ws:
            yield connection_cls(ws, proc=None), await peer


@pytest.mark.parametrize("code", [1000, 1011])
def test_close_fails_pending_command_and_event(connection_cls, code):
    async def run():
        async with _connection(connection_cls) as (conn, peer):
            event = asyncio.create_task(conn.wait_for_event("Page.loadEventFired"))
            command = asyncio.create_task(conn.cdp("Page.enable"))
            await asyncio.wait_for(peer.recv(), timeout=1.0)
            await peer.close(code=code)

            done, pending = await asyncio.wait([command, event], timeout=1.0)
            if pending:
                names = sorted(task.get_coro().__name__ for task in pending)
                pytest.fail(f"Still pending after 1s: {', '.join(names)}")
            for task in done:
                with pytest.raises(ConnectionError):
                    await task
            await conn._recv_task
            assert not conn._pending
            assert not conn._event_listeners

    asyncio.run(run())


def test_reply_and_event_before_clean_close(connection_cls):
    async def run():
        async with _connection(connection_cls) as (conn, peer):
            async with asyncio.timeout(1.0):
                event = asyncio.create_task(conn.wait_for_event("Page.loadEventFired"))
                command = asyncio.create_task(conn.cdp("Page.enable"))
                request = json.loads(await peer.recv())
                reply = {"id": request["id"], "result": {}}
                notification = {
                    "method": "Page.loadEventFired",
                    "params": {"timestamp": 42},
                }
                await peer.send(json.dumps(reply))
                await peer.send(json.dumps(notification))
                assert await command == reply
                assert await event == notification["params"]

                closing = asyncio.create_task(peer.close())
                with pytest.raises(ConnectionError):
                    await conn.wait_for_event("Page.loadEventFired")
                await closing
            assert not conn._pending
            assert not conn._event_listeners

    asyncio.run(run())


def test_wait_for_event_after_clean_close(connection_cls):
    async def run():
        async with _connection(connection_cls) as (conn, peer):
            await peer.close()
            await conn._ws.wait_closed()
            with pytest.raises(ConnectionError):
                await asyncio.wait_for(
                    conn.wait_for_event("Page.loadEventFired"), timeout=1.0
                )
            assert not conn._event_listeners

    asyncio.run(run())


def test_cdp_after_clean_close_leaves_no_pending_command(connection_cls):
    async def run():
        async with _connection(connection_cls) as (conn, peer):
            await peer.close()
            await conn._ws.wait_closed()
            async with asyncio.timeout(1.0):
                with pytest.raises(ConnectionClosedOK):
                    await conn.cdp("Page.enable")
            assert not conn._pending

    asyncio.run(run())
