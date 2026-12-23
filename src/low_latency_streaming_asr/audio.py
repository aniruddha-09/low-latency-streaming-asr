"""WAV I/O, resampling, and fixed-size audio chunking."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SAMPLE_RATE = 16000


def load_audio(path: str | Path, target_sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Load a mono float32 waveform at ``target_sr``."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = audio[:, 0]
    if sr != target_sr:
        mono = resample(mono, sr, target_sr)
    return np.ascontiguousarray(mono, dtype=np.float32)


def resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return np.asarray(audio, dtype=np.float32)
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError("sample rates must be positive")
    gcd = np.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    out = resample_poly(np.asarray(audio, dtype=np.float32), up, down)
    return np.ascontiguousarray(out, dtype=np.float32)


def iter_chunks(audio: np.ndarray, chunk_samples: int) -> list[np.ndarray]:
    """Split ``audio`` into contiguous chunks of ``chunk_samples``.

    The last chunk may be shorter. An empty input yields an empty list.
    """
    if chunk_samples <= 0:
        raise ValueError("chunk_samples must be positive")
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return []
    chunks = []
    for start in range(0, x.size, chunk_samples):
        chunks.append(x[start : start + chunk_samples])
    return chunks


def chunk_duration_samples(sample_rate: int, chunk_ms: float) -> int:
    if sample_rate <= 0 or chunk_ms <= 0:
        raise ValueError("sample_rate and chunk_ms must be positive")
    return max(1, int(round(sample_rate * chunk_ms / 1000.0)))
