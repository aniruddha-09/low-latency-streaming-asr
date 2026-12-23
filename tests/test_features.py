import numpy as np

from low_latency_streaming_asr.features import StreamingLogMel, log_mel_frames


def test_streaming_frames_match_offline_frames():
    rng = np.random.default_rng(0)
    audio = rng.normal(0, 0.05, 16000).astype(np.float32)
    offline = log_mel_frames(audio)
    frontend = StreamingLogMel()
    for start in range(0, audio.size, 320):
        frontend.accept(audio[start : start + 320])
    frontend.finish()
    streamed = frontend.frames.window(0, frontend.num_frames)
    assert streamed.shape == offline.shape
    np.testing.assert_allclose(streamed, offline, rtol=1e-5, atol=1e-5)
    assert offline.shape[1] == 80
    assert offline.shape[0] > 90
