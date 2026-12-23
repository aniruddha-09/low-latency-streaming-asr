"""Streaming log-mel frontend matched to the NeMo FastConformer exports.

Settings follow the librosa-style filterbank those checkpoints were trained
with: 16 kHz, 25 ms Hann window, 10 ms hop, 80 mel bins, no dither, no DC
removal, ``snip_edges=False``. The exported streaming models used here carry
an empty ``normalize_type``, so no utterance-level mean/variance norm is
applied. That is what makes the frontend causal.
"""

from __future__ import annotations

import numpy as np

try:
    import kaldi_native_fbank as knf
except ImportError as exc:  # pragma: no cover
    raise ImportError("kaldi-native-fbank is required for feature extraction") from exc

from low_latency_streaming_asr.ring_buffer import FrameStore

SAMPLE_RATE = 16000
FEATURE_DIM = 80
FRAME_SHIFT_SEC = 0.01


class StreamingLogMel:
    """Incremental 80-bin log-mel extractor."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, feature_dim: int = FEATURE_DIM) -> None:
        if sample_rate != SAMPLE_RATE:
            raise ValueError("this frontend is fixed at 16 kHz")
        self.sample_rate = sample_rate
        self.feature_dim = feature_dim
        self._fbank = self._new_fbank()
        self.frames = FrameStore(feature_dim)
        self._pulled = 0
        self.finished = False
        self.samples_accepted = 0

    def _new_fbank(self) -> "knf.OnlineFbank":
        opts = knf.FbankOptions()
        opts.frame_opts.samp_freq = float(self.sample_rate)
        opts.frame_opts.dither = 0.0
        opts.frame_opts.remove_dc_offset = False
        opts.frame_opts.window_type = "hann"
        opts.frame_opts.snip_edges = False
        opts.frame_opts.frame_shift_ms = 10.0
        opts.frame_opts.frame_length_ms = 25.0
        opts.mel_opts.num_bins = self.feature_dim
        opts.mel_opts.low_freq = 0.0
        opts.mel_opts.high_freq = 0.0
        opts.mel_opts.is_librosa = True
        return knf.OnlineFbank(opts)

    def accept(self, samples: np.ndarray) -> int:
        if self.finished:
            raise RuntimeError("cannot accept audio after finish()")
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if x.size:
            self._fbank.accept_waveform(self.sample_rate, x)
            self.samples_accepted += int(x.size)
        return self._pull()

    def finish(self) -> int:
        if not self.finished:
            self._fbank.input_finished()
            self.finished = True
        return self._pull()

    def _pull(self) -> int:
        ready = int(self._fbank.num_frames_ready)
        added = 0
        while self._pulled < ready:
            frame = np.asarray(self._fbank.get_frame(self._pulled), dtype=np.float32)
            self.frames.append(frame)
            self._pulled += 1
            added += 1
        return added

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    def reset(self) -> None:
        self._fbank = self._new_fbank()
        self.frames.clear()
        self._pulled = 0
        self.finished = False
        self.samples_accepted = 0


def log_mel_frames(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Offline helper used by tests: full-utterance frames as ``(T, 80)``."""
    frontend = StreamingLogMel(sample_rate=sample_rate)
    frontend.accept(np.asarray(audio, dtype=np.float32))
    frontend.finish()
    n = frontend.num_frames
    if n == 0:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)
    return frontend.frames.window(0, n)
