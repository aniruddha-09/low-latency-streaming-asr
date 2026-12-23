"""Encoder and prediction-network cache tensors for cache-aware streaming."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EncoderCacheSpec:
    layers: int
    channel_frames: int
    d_model: int
    conv_context: int

    def validate(self) -> None:
        for name in ("layers", "channel_frames", "d_model", "conv_context"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")


class EncoderCache:
    """Holds ``cache_last_channel``, ``cache_last_time``, and the length counter.

    Shapes match the streaming NeMo ONNX encoder:
    - channel: ``(1, layers, channel_frames, d_model)``
    - time: ``(1, layers, d_model, conv_context)``
    - channel_len: ``(1,)`` int64
    """

    def __init__(self, spec: EncoderCacheSpec) -> None:
        spec.validate()
        self.spec = spec
        self.reset()

    def reset(self) -> None:
        s = self.spec
        self.channel = np.zeros((1, s.layers, s.channel_frames, s.d_model), dtype=np.float32)
        self.time = np.zeros((1, s.layers, s.d_model, s.conv_context), dtype=np.float32)
        self.channel_len = np.zeros((1,), dtype=np.int64)

    def update(self, channel: np.ndarray, time: np.ndarray, channel_len: np.ndarray) -> None:
        channel = np.asarray(channel, dtype=np.float32)
        time = np.asarray(time, dtype=np.float32)
        channel_len = np.asarray(channel_len, dtype=np.int64)
        if channel.shape != self.channel.shape:
            raise ValueError(f"channel cache shape {channel.shape} != {self.channel.shape}")
        if time.shape != self.time.shape:
            raise ValueError(f"time cache shape {time.shape} != {self.time.shape}")
        if channel_len.shape != self.channel_len.shape:
            raise ValueError(f"channel_len shape {channel_len.shape} != {self.channel_len.shape}")
        self.channel = np.ascontiguousarray(channel)
        self.time = np.ascontiguousarray(time)
        self.channel_len = np.ascontiguousarray(channel_len)

    def snapshot(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.channel.copy(), self.time.copy(), self.channel_len.copy()


@dataclass
class DecoderCacheSpec:
    layers: int
    hidden: int

    def validate(self) -> None:
        if self.layers <= 0 or self.hidden <= 0:
            raise ValueError("decoder layers and hidden size must be positive")


class DecoderCache:
    """LSTM state of the RNNT prediction network. Shape ``(layers, 1, hidden)``."""

    def __init__(self, spec: DecoderCacheSpec) -> None:
        spec.validate()
        self.spec = spec
        self.reset()

    def reset(self) -> None:
        shape = (self.spec.layers, 1, self.spec.hidden)
        self.state0 = np.zeros(shape, dtype=np.float32)
        self.state1 = np.zeros(shape, dtype=np.float32)
        self.output: np.ndarray | None = None
        self.last_token: int | None = None

    def update(self, state0: np.ndarray, state1: np.ndarray, output: np.ndarray, token: int) -> None:
        state0 = np.asarray(state0, dtype=np.float32)
        state1 = np.asarray(state1, dtype=np.float32)
        if state0.shape != self.state0.shape or state1.shape != self.state1.shape:
            raise ValueError("decoder state shape mismatch")
        self.state0 = np.ascontiguousarray(state0)
        self.state1 = np.ascontiguousarray(state1)
        self.output = np.ascontiguousarray(output, dtype=np.float32)
        self.last_token = int(token)
