"""Transcript normalization and word error rate."""

from __future__ import annotations

import re

_NON_WORD = re.compile(r"[^a-z0-9' ]+")
_SPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lowercase, drop punctuation except apostrophes, collapse whitespace."""
    lowered = text.lower().replace("’", "'")
    cleaned = _NON_WORD.sub(" ", lowered)
    return _SPACE.sub(" ", cleaned).strip()


def words(text: str) -> list[str]:
    norm = normalize_text(text)
    return norm.split() if norm else []


def edit_distance(ref: list[str], hyp: list[str]) -> tuple[int, int, int, int]:
    """Return ``(distance, substitutions, deletions, insertions)``."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]  # 1 sub/match, 2 del, 3 ins
    for i in range(1, n + 1):
        dp[i][0] = i
        bt[i][0] = 2
    for j in range(1, m + 1):
        dp[0][j] = j
        bt[0][j] = 3
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                bt[i][j] = 0
                continue
            sub = dp[i - 1][j - 1] + 1
            delete = dp[i - 1][j] + 1
            insert = dp[i][j - 1] + 1
            best = min(sub, delete, insert)
            dp[i][j] = best
            bt[i][j] = 1 if best == sub else (2 if best == delete else 3)
    i, j = n, m
    sub = delete = insert = 0
    while i > 0 or j > 0:
        op = bt[i][j]
        if op == 0:
            i -= 1
            j -= 1
        elif op == 1:
            sub += 1
            i -= 1
            j -= 1
        elif op == 2:
            delete += 1
            i -= 1
        else:
            insert += 1
            j -= 1
    return dp[n][m], sub, delete, insert


def wer(reference: str, hypothesis: str) -> dict[str, float | int]:
    ref = words(reference)
    hyp = words(hypothesis)
    dist, sub, delete, insert = edit_distance(ref, hyp)
    denom = max(1, len(ref))
    return {
        "wer": dist / denom if ref else (0.0 if not hyp else 1.0),
        "errors": dist,
        "ref_words": len(ref),
        "substitutions": sub,
        "deletions": delete,
        "insertions": insert,
    }


def align_words(ref: list[str], hyp: list[str]) -> list[tuple[int | None, int | None]]:
    """Levenshtein alignment as ``(ref_index or None, hyp_index or None)`` pairs."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
        bt[i][0] = 2
    for j in range(1, m + 1):
        dp[0][j] = j
        bt[0][j] = 3
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                bt[i][j] = 0
                continue
            sub = dp[i - 1][j - 1] + 1
            delete = dp[i - 1][j] + 1
            insert = dp[i][j - 1] + 1
            best = min(sub, delete, insert)
            dp[i][j] = best
            bt[i][j] = 1 if best == sub else (2 if best == delete else 3)
    pairs: list[tuple[int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        op = bt[i][j]
        if op == 0 or op == 1:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif op == 2:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    pairs.reverse()
    return pairs
