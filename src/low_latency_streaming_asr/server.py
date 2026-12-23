"""Small WebSocket demo: browser microphone or a WAV streamed in real time."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np

from low_latency_streaming_asr.model import StreamingTransducer
from low_latency_streaming_asr.session import StreamingSession

WEB_DIR = Path(__file__).resolve().parent / "web"


def _hypothesis_payload(session: StreamingSession) -> dict:
    hyp = session.partial()
    return {
        "text": hyp.text,
        "committed": hyp.committed_text,
        "partial": hyp.partial_text,
        "is_final": hyp.is_final,
        "audio_time_sec": hyp.audio_time_sec,
    }


async def _handler(websocket, model: StreamingTransducer) -> None:
    session = StreamingSession(model)
    await websocket.send(json.dumps({"type": "ready", "lookahead_ms": model.meta.lookahead_ms}))
    try:
        async for message in websocket:
            if isinstance(message, bytes):
                samples = np.frombuffer(message, dtype=np.float32)
                session.feed_audio(samples)
                await websocket.send(json.dumps({"type": "partial", **_hypothesis_payload(session)}))
                continue
            try:
                payload = json.loads(message)
            except json.JSONDecodeError:
                await websocket.send(json.dumps({"type": "error", "error": "invalid json"}))
                continue
            kind = payload.get("type")
            if kind == "reset":
                session.reset()
                await websocket.send(json.dumps({"type": "ready", "lookahead_ms": model.meta.lookahead_ms}))
            elif kind == "finish":
                session.finish()
                await websocket.send(json.dumps({"type": "final", **_hypothesis_payload(session)}))
            else:
                await websocket.send(json.dumps({"type": "error", "error": f"unknown type {kind}"}))
    finally:
        session.finish()


async def _main(host: str, port: int, model: StreamingTransducer) -> None:
    from websockets.asyncio.server import serve as ws_serve
    from websockets.datastructures import Headers
    from websockets.http11 import Response

    index = (WEB_DIR / "index.html").read_bytes()

    def process_request(connection, request):
        upgrade = request.headers.get("Upgrade", "")
        if upgrade.lower() == "websocket":
            return None
        if request.path in ("/", "/index.html"):
            headers = Headers([("Content-Type", "text/html; charset=utf-8")])
            return Response(200, "OK", headers, index)
        return None

    async with ws_serve(
        lambda ws: _handler(ws, model),
        host,
        port,
        process_request=process_request,
        max_size=8 * 1024 * 1024,
    ):
        print(f"listening on http://{host}:{port}/", flush=True)
        await asyncio.Future()


def serve(
    host: str = "127.0.0.1",
    port: int = 8765,
    lookahead_ms: int = 80,
    model_root: str | Path = "models",
    threads: int = 2,
) -> None:
    model = StreamingTransducer.from_pretrained(
        lookahead_ms=lookahead_ms,
        model_root=model_root,
        threads=threads,
    )
    asyncio.run(_main(host, port, model))
