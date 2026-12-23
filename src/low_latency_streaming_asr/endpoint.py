"""Energy and trailing-blank endpointing for fast final commits at pauses."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EndpointConfig:
    # Trailing encoder frames with no emitted token. One frame is 80 ms.
    min_trailing_blank_frames: int = 4
    # RMS below this, on the latest 30 ms of audio, counts as silence.
    silence_rms: float = 0.01
    # Require this much contiguous silence before an energy endpoint.
    min_silence_sec: float = 0.32
    sample_rate: int = 16000


class Endpointer:
    """Tracks trailing silence and decides when the open word may be closed."""

    def __init__(self, config: EndpointConfig | None = None) -> None:
        self.config = config or EndpointConfig()
        self.reset()

    def reset(self) -> None:
        self.silence_samples = 0
        self.seen_speech = False
        self.trailing_blank_frames = 0

    def accept_audio(self, samples: np.ndarray) -> None:
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return
        rms = float(np.sqrt(np.mean(np.square(x)) + 1e-12))
        if rms >= self.config.silence_rms:
            self.seen_speech = True
            self.silence_samples = 0
        else:
            self.silence_samples += int(x.size)

    def set_trailing_blanks(self, frames: int) -> None:
        self.trailing_blank_frames = max(0, int(frames))

    @property
    def silence_sec(self) -> float:
        return self.silence_samples / float(self.config.sample_rate)

    def should_close_word(self) -> bool:
        if not self.seen_speech:
            return False
        blanks_ok = self.trailing_blank_frames >= self.config.min_trailing_blank_frames
        silence_ok = self.silence_sec >= self.config.min_silence_sec
        return blanks_ok and silence_ok
