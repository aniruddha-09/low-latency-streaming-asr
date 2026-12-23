"""Latency, flicker, and percentile helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from low_latency_streaming_asr.commit import flicker_events
from low_latency_streaming_asr.session import Word
from low_latency_streaming_asr.text import align_words, words


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    if not 0.0 <= q <= 100.0:
        raise ValueError("q must be in [0, 100]")
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def summarize_latencies(values: list[float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "mean": float(np.mean(values)) if values else None,
        "p50": percentile(values, 50),
        "p90": percentile(values, 90),
        "p99": percentile(values, 99),
    }


@dataclass
class WordLatency:
    word: str
    ref_end_sec: float
    commit_audio_sec: float
    latency_sec: float


def finalization_latencies(
    reference_words: list[Word],
    hypothesis_words: list[Word],
    clock: str = "audio",
) -> list[WordLatency]:
    """Latency from reference word end to hypothesis commit.

    Reference words come from the same model's full-utterance decode and
    carry encoder timestamps. Hypothesis words must be committed and carry
    ``commit_audio_sec`` (audio received when the word became final) or
    ``commit_wall_sec``. Only exact word matches in the Levenshtein alignment
    are scored, so substitutions do not create nonsense latencies.

    Negative values are clamped to zero only in the returned summary path;
    the raw latency is kept so a commit that lands before the reference end
    (timestamp jitter) stays visible.
    """
    ref_tokens = [w.text.lower() for w in reference_words]
    hyp_tokens = [w.text.lower() for w in hypothesis_words]
    out: list[WordLatency] = []
    for ref_i, hyp_i in align_words(ref_tokens, hyp_tokens):
        if ref_i is None or hyp_i is None:
            continue
        if ref_tokens[ref_i] != hyp_tokens[hyp_i]:
            continue
        hyp = hypothesis_words[hyp_i]
        ref = reference_words[ref_i]
        if clock == "audio":
            commit_t = hyp.commit_audio_sec
        elif clock == "wall":
            commit_t = hyp.commit_wall_sec
        else:
            raise ValueError("clock must be 'audio' or 'wall'")
        if commit_t is None:
            continue
        out.append(
            WordLatency(
                word=ref.text,
                ref_end_sec=ref.end_sec,
                commit_audio_sec=float(commit_t),
                latency_sec=float(commit_t) - float(ref.end_sec),
            )
        )
    return out


def first_partial_latency(
    events: list[tuple[float, str]],
    origin_sec: float = 0.0,
) -> float | None:
    """``events`` are ``(time_sec, partial_or_committed_text)`` in order."""
    for t, text in events:
        if text.strip():
            return float(t) - float(origin_sec)
    return None


def partial_rewrite_rate(partial_history: list[str]) -> dict[str, float | int]:
    updates = max(0, len(partial_history) - 1)
    rewrites = flicker_events(partial_history)
    return {
        "partial_updates": updates,
        "rewrites": rewrites,
        "rewrite_rate": (rewrites / updates) if updates else 0.0,
    }


def reference_words_from_hypothesis(words_in: list[Word]) -> list[Word]:
    """Use finalized model words as the timestamp reference."""
    return [
        Word(
            text=w.text,
            start_sec=w.start_sec,
            end_sec=w.end_sec,
            committed=True,
        )
        for w in words_in
        if w.text.strip()
    ]


def transcript_words(text: str) -> list[str]:
    return words(text)
