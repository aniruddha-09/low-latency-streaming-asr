import numpy as np
import pytest

from low_latency_streaming_asr.cache import (
    DecoderCache,
    DecoderCacheSpec,
    EncoderCache,
    EncoderCacheSpec,
)


def test_encoder_cache_reset_and_update():
    spec = EncoderCacheSpec(layers=2, channel_frames=4, d_model=3, conv_context=2)
    cache = EncoderCache(spec)
    assert cache.channel.shape == (1, 2, 4, 3)
    assert cache.time.shape == (1, 2, 3, 2)
    assert cache.channel_len.tolist() == [0]
    channel = np.ones_like(cache.channel)
    time = np.full_like(cache.time, 2)
    length = np.array([4], dtype=np.int64)
    cache.update(channel, time, length)
    assert cache.channel_len.tolist() == [4]
    snap = cache.snapshot()
    cache.reset()
    assert cache.channel_len.tolist() == [0]
    assert snap[2].tolist() == [4]


def test_encoder_cache_rejects_shape_mismatch():
    cache = EncoderCache(EncoderCacheSpec(1, 2, 3, 1))
    with pytest.raises(ValueError):
        cache.update(np.zeros((1, 1, 1, 1), np.float32), cache.time, cache.channel_len)


def test_decoder_cache_update():
    cache = DecoderCache(DecoderCacheSpec(layers=1, hidden=4))
    out = np.zeros((1, 4, 1), dtype=np.float32)
    cache.update(np.ones_like(cache.state0), np.ones_like(cache.state1), out, token=7)
    assert cache.last_token == 7
    cache.reset()
    assert cache.last_token is None
    assert cache.output is None
