import numpy as np

from low_latency_streaming_asr.endpoint import EndpointConfig, Endpointer


def test_endpoint_requires_speech_then_silence_and_blanks():
    ep = Endpointer(EndpointConfig(min_trailing_blank_frames=3, min_silence_sec=0.2, silence_rms=0.01))
    speech = np.full(1600, 0.2, dtype=np.float32)
    silence = np.zeros(1600, dtype=np.float32)
    ep.accept_audio(speech)
    ep.set_trailing_blanks(4)
    assert ep.should_close_word() is False
    ep.accept_audio(silence)
    ep.accept_audio(silence)
    assert ep.silence_sec >= 0.2
    assert ep.should_close_word() is True
    ep.accept_audio(speech)
    assert ep.should_close_word() is False
