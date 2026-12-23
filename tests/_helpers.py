"""Shared test helpers. Keep this module free of pytest collection side effects."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def model_available(lookahead_ms: int = 80) -> bool:
    path = ROOT / "models" / f"fastconformer-transducer-{lookahead_ms}ms-int8" / "encoder.int8.onnx"
    return path.is_file()
