from pathlib import Path

import numpy as np
import pytest

from low_latency_streaming_asr.audio import load_audio
from low_latency_streaming_asr.session import StreamingSession, transcribe_offline
from tests.conftest import model_available

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = Path("/tmp/asr-probe/sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8/test_wavs/0.wav")

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def model():
    if not model_available(80):
        pytest.skip("80 ms model is not downloaded")
    from low_latency_streaming_asr.model import StreamingTransducer

    return StreamingTransducer.from_pretrained(lookahead_ms=80, model_root=ROOT / "models", threads=2)


def _sample_audio():
    if not SAMPLE.is_file():
        pytest.skip("sample wav is not available")
    return load_audio(SAMPLE)


def test_chunked_feed_matches_single_feed(model):
    audio = _sample_audio()
    whole = StreamingSession(model)
    whole.feed_audio(audio)
    whole_text = whole.finish().committed_text

    chunked = StreamingSession(model)
    for start in range(0, audio.size, 320):
        chunked.feed_audio(audio[start : start + 320])
    chunked_text = chunked.finish().committed_text
    assert chunked_text == whole_text
    assert "nightfall" in whole_text


def test_streaming_final_matches_offline_baseline(model):
    audio = _sample_audio()
    session = StreamingSession(model)
    for start in range(0, len(audio), 480):
        session.feed_audio(audio[start : start + 480])
    streamed = session.finish().committed_text
    offline = transcribe_offline(model, audio).committed_text
    assert streamed == offline


def test_committed_prefix_never_rewrites(model):
    audio = _sample_audio()
    session = StreamingSession(model)
    previous = ""
    for start in range(0, len(audio), 320):
        hyp = session.feed_audio(audio[start : start + 320])
        assert hyp.committed_text.startswith(previous)
        previous = hyp.committed_text
    final = session.finish()
    assert final.committed_text.startswith(previous)
    assert final.partial_text == ""
