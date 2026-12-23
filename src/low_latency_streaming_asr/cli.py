"""Command-line transcription, live server, and benchmark entry points."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from low_latency_streaming_asr.audio import chunk_duration_samples, iter_chunks, load_audio
from low_latency_streaming_asr.model import LOOKAHEAD_CHOICES, StreamingTransducer
from low_latency_streaming_asr.session import StreamingSession


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--lookahead-ms", type=int, default=80, choices=LOOKAHEAD_CHOICES)
    parser.add_argument("--model-root", type=Path, default=Path("models"))
    parser.add_argument("--threads", type=int, default=2)


def cmd_transcribe(args: argparse.Namespace) -> int:
    audio = load_audio(args.wav)
    model = StreamingTransducer.from_pretrained(
        lookahead_ms=args.lookahead_ms,
        model_root=args.model_root,
        threads=args.threads,
    )
    session = StreamingSession(model)
    chunk = chunk_duration_samples(16000, args.chunk_ms)
    t0 = time.perf_counter()
    emitted = 0.0
    last_partial = ""
    for piece in iter_chunks(audio, chunk):
        if args.realtime:
            target = emitted + (len(piece) / 16000.0)
            delay = target - (time.perf_counter() - t0)
            if delay > 0:
                time.sleep(delay)
        hyp = session.feed_audio(piece)
        emitted += len(piece) / 16000.0
        if hyp.partial_text != last_partial or hyp.newly_committed:
            stamp = time.perf_counter() - t0
            print(
                f"[{stamp:7.3f}s] final: {hyp.committed_text} | partial: {hyp.partial_text}",
                flush=True,
            )
            last_partial = hyp.partial_text
    hyp = session.finish()
    wall = time.perf_counter() - t0
    duration = len(audio) / 16000.0
    print(hyp.committed_text)
    if args.json:
        payload = {
            "text": hyp.committed_text,
            "audio_sec": duration,
            "wall_sec": wall,
            "rtf": wall / duration if duration else None,
            "lookahead_ms": args.lookahead_ms,
            "realtime": bool(args.realtime),
        }
        Path(args.json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from low_latency_streaming_asr.server import serve

    serve(
        host=args.host,
        port=args.port,
        lookahead_ms=args.lookahead_ms,
        model_root=args.model_root,
        threads=args.threads,
    )
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    from low_latency_streaming_asr.bench import main as bench_main

    return bench_main(args.bench_args)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="low-latency-streaming-asr",
        description="CPU streaming ASR with low word-finalization latency.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    transcribe = sub.add_parser("transcribe", help="Transcribe a WAV file.")
    transcribe.add_argument("wav", type=Path)
    transcribe.add_argument("--chunk-ms", type=float, default=20.0)
    transcribe.add_argument(
        "--realtime",
        action="store_true",
        help="Sleep so audio is fed at playback speed.",
    )
    transcribe.add_argument("--json", type=Path, default=None)
    _add_model_args(transcribe)
    transcribe.set_defaults(func=cmd_transcribe)

    serve = sub.add_parser("serve", help="Run the WebSocket demo server.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    _add_model_args(serve)
    serve.set_defaults(func=cmd_serve)

    bench = sub.add_parser("bench", help="Run the benchmark harness.")
    bench.add_argument("bench_args", nargs=argparse.REMAINDER)
    bench.set_defaults(func=cmd_bench)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
