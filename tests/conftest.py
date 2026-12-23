from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL_80 = ROOT / "models" / "fastconformer-transducer-80ms-int8" / "encoder.int8.onnx"


def pytest_configure(config):
    config.addinivalue_line("markers", "model: needs downloaded ONNX weights")


@pytest.fixture(scope="session")
def model_root() -> Path:
    return ROOT / "models"


def model_available(lookahead_ms: int = 80) -> bool:
    path = ROOT / "models" / f"fastconformer-transducer-{lookahead_ms}ms-int8" / "encoder.int8.onnx"
    return path.is_file()
