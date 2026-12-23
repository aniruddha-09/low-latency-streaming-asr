import numpy as np
import pytest

from low_latency_streaming_asr.ring_buffer import FrameStore, SampleRing


def test_ring_keeps_latest_samples_across_wrap():
    ring = SampleRing(5)
    ring.write(np.array([1, 2, 3], dtype=np.float32))
    ring.write(np.array([4, 5, 6, 7], dtype=np.float32))
    assert len(ring) == 5
    np.testing.assert_array_equal(ring.read_latest(5), np.array([3, 4, 5, 6, 7], dtype=np.float32))
    np.testing.assert_array_equal(ring.read_latest(2), np.array([6, 7], dtype=np.float32))
    assert ring.total_written == 7


def test_ring_write_larger_than_capacity():
    ring = SampleRing(4)
    ring.write(np.arange(10, dtype=np.float32))
    np.testing.assert_array_equal(ring.read_latest(4), np.array([6, 7, 8, 9], dtype=np.float32))


def test_ring_rejects_bad_capacity():
    with pytest.raises(ValueError):
        SampleRing(0)


def test_frame_store_window_and_discard():
    store = FrameStore(2)
    for i in range(5):
        store.append(np.array([i, i + 0.5], dtype=np.float32))
    window = store.window(1, 3)
    assert window.shape == (3, 2)
    np.testing.assert_array_equal(window[0], np.array([1, 1.5], dtype=np.float32))
    store.discard_before(2)
    assert store.origin == 2
    assert len(store) == 5
    with pytest.raises(IndexError):
        store.window(0, 1)
    padded = store.window(4, 3)
    np.testing.assert_array_equal(padded[0], np.array([4, 4.5], dtype=np.float32))
    np.testing.assert_array_equal(padded[1], np.zeros(2, dtype=np.float32))
