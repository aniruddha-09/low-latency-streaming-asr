import numpy as np
import pytest

from low_latency_streaming_asr.audio import chunk_duration_samples, iter_chunks, resample


def test_iter_chunks_covers_audio_without_overlap():
    audio = np.arange(10, dtype=np.float32)
    chunks = iter_chunks(audio, 4)
    assert [c.size for c in chunks] == [4, 4, 2]
    np.testing.assert_array_equal(np.concatenate(chunks), audio)


def test_iter_chunks_empty():
    assert iter_chunks(np.zeros(0, dtype=np.float32), 4) == []


def test_iter_chunks_rejects_nonpositive():
    with pytest.raises(ValueError):
        iter_chunks(np.zeros(3, dtype=np.float32), 0)


def test_chunk_duration_samples():
    assert chunk_duration_samples(16000, 20) == 320


def test_resample_changes_length():
    audio = np.sin(np.linspace(0, 8, 8000, dtype=np.float32))
    out = resample(audio, 8000, 16000)
    assert abs(out.size - 16000) <= 2
