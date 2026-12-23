from low_latency_streaming_asr.metrics import (
    finalization_latencies,
    first_partial_latency,
    partial_rewrite_rate,
    percentile,
    summarize_latencies,
)
from low_latency_streaming_asr.session import Word
from low_latency_streaming_asr.text import wer


def _word(text, end, commit=None):
    return Word(
        text=text,
        start_sec=max(0.0, end - 0.2),
        end_sec=end,
        committed=commit is not None,
        commit_audio_sec=commit,
        commit_wall_sec=commit,
    )


def test_percentile_and_summary():
    values = [0.1, 0.2, 0.3, 0.4, 1.0]
    assert percentile(values, 50) == 0.3
    summary = summarize_latencies(values)
    assert summary["count"] == 5
    assert summary["p50"] == 0.3
    assert summary["p90"] is not None
    assert summarize_latencies([])["p50"] is None


def test_finalization_latency_uses_matched_words_only():
    ref = [_word("hello", 1.0), _word("world", 1.6)]
    hyp = [_word("hello", 1.0, commit=1.24), _word("there", 1.6, commit=1.9)]
    rows = finalization_latencies(ref, hyp, clock="audio")
    assert len(rows) == 1
    assert rows[0].word == "hello"
    assert abs(rows[0].latency_sec - 0.24) < 1e-9


def test_first_partial_and_rewrite_rate():
    assert first_partial_latency([(0.1, ""), (0.3, "hi")]) == 0.3
    assert first_partial_latency([(0.1, "")]) is None
    rate = partial_rewrite_rate(["", "he", "hello", "hell", "hello"])
    assert rate["rewrites"] == 1
    assert rate["partial_updates"] == 4


def test_wer_exact_and_substitution():
    assert wer("HELLO WORLD", "hello world")["wer"] == 0.0
    score = wer("hello world", "hello there")
    assert score["substitutions"] == 1
    assert score["wer"] == 0.5
