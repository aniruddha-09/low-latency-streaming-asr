"""Fixed-capacity sample ring and an append-only feature frame store."""

from __future__ import annotations

import numpy as np


class SampleRing:
    """Mono float32 ring buffer.

    ``write`` appends samples and drops the oldest ones when the buffer is
    full. ``read_latest`` returns the most recent ``n`` samples, oldest first.
    """

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self._buf = np.zeros(self.capacity, dtype=np.float32)
        self._start = 0
        self._size = 0
        self.total_written = 0

    def __len__(self) -> int:
        return self._size

    def write(self, samples: np.ndarray) -> None:
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return
        self.total_written += int(x.size)
        if x.size >= self.capacity:
            self._buf[:] = x[-self.capacity :]
            self._start = 0
            self._size = self.capacity
            return
        write_at = (self._start + self._size) % self.capacity
        first = min(int(x.size), self.capacity - write_at)
        self._buf[write_at : write_at + first] = x[:first]
        rest = int(x.size) - first
        if rest:
            self._buf[:rest] = x[first:]
        new_size = self._size + int(x.size)
        if new_size > self.capacity:
            self._start = (self._start + (new_size - self.capacity)) % self.capacity
            self._size = self.capacity
        else:
            self._size = new_size

    def read_latest(self, n: int) -> np.ndarray:
        if n < 0:
            raise ValueError("n must be >= 0")
        n = min(n, self._size)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        start = (self._start + self._size - n) % self.capacity
        if start + n <= self.capacity:
            return self._buf[start : start + n].copy()
        first = self.capacity - start
        out = np.empty(n, dtype=np.float32)
        out[:first] = self._buf[start:]
        out[first:] = self._buf[: n - first]
        return out

    def clear(self) -> None:
        self._start = 0
        self._size = 0
        self.total_written = 0
        self._buf.fill(0)


class FrameStore:
    """Append-only log-mel frames with a discard cursor.

    Frames before ``origin`` have been dropped. Indexing uses absolute frame
    numbers counted from the start of the stream.
    """

    def __init__(self, feature_dim: int) -> None:
        if feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        self.feature_dim = int(feature_dim)
        self._frames: list[np.ndarray] = []
        self.origin = 0

    def __len__(self) -> int:
        return self.origin + len(self._frames)

    def append(self, frame: np.ndarray) -> None:
        vec = np.asarray(frame, dtype=np.float32).reshape(-1)
        if vec.shape[0] != self.feature_dim:
            raise ValueError(f"expected dim {self.feature_dim}, got {vec.shape[0]}")
        self._frames.append(vec.copy())

    def window(self, start: int, length: int) -> np.ndarray:
        """Return frames ``[start, start+length)`` as ``(length, dim)``.

        Missing frames past the end are filled with zeros. Frames before
        ``origin`` raise, because they have already been discarded.
        """
        if start < self.origin:
            raise IndexError(f"frame {start} was discarded (origin={self.origin})")
        if length < 0:
            raise ValueError("length must be >= 0")
        out = np.zeros((length, self.feature_dim), dtype=np.float32)
        for i in range(length):
            local = start + i - self.origin
            if 0 <= local < len(self._frames):
                out[i] = self._frames[local]
        return out

    def discard_before(self, absolute_index: int) -> None:
        if absolute_index <= self.origin:
            return
        drop = min(absolute_index - self.origin, len(self._frames))
        if drop:
            del self._frames[:drop]
            self.origin += drop

    def clear(self) -> None:
        self._frames.clear()
        self.origin = 0
