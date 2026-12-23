"""Partial versus final word commit policy.

Cache-aware greedy RNNT emits each token once. Tokens are therefore stable,
but a word is not known to be finished until either the next word starts or
the endpointer decides the utterance (or a pause) has closed the word.

Policy
------
* Tokens are grouped into words on the SentencePiece word-boundary marker.
* Every word except the last is committed as soon as the next word begins.
* The last word stays partial until ``close_open_word`` is set, which happens
  on an endpoint (trailing silence) or at ``finish()``.
* Committed words are append-only and are never revised.
"""

from __future__ import annotations

from dataclasses import dataclass, field


WORD_BOUNDARY = "▁"


@dataclass(frozen=True)
class Token:
    text: str
    frame: int
    time_sec: float


@dataclass
class TimedWord:
    text: str
    start_sec: float
    end_sec: float
    start_frame: int
    end_frame: int


@dataclass
class CommitSnapshot:
    committed: list[TimedWord] = field(default_factory=list)
    partial: list[TimedWord] = field(default_factory=list)
    newly_committed: list[TimedWord] = field(default_factory=list)

    @property
    def committed_text(self) -> str:
        return " ".join(w.text for w in self.committed)

    @property
    def partial_text(self) -> str:
        return " ".join(w.text for w in self.partial)

    @property
    def text(self) -> str:
        parts = [self.committed_text, self.partial_text]
        return " ".join(p for p in parts if p)


def tokens_to_words(tokens: list[Token], frame_shift_sec: float = 0.08) -> list[TimedWord]:
    """Group BPE tokens into words.

    A token whose text starts with ``▁`` begins a new word. The first token
    also begins a word even if the marker is missing. Word end time is the
    last token's timestamp plus one encoder frame, so a word that ends on
    frame ``t`` is treated as ending at ``(t + 1) * frame_shift``.
    """
    words: list[TimedWord] = []
    current_pieces: list[str] = []
    start_frame = 0
    start_sec = 0.0
    end_frame = 0
    end_sec = 0.0

    def flush() -> None:
        if not current_pieces:
            return
        text = "".join(current_pieces).replace(WORD_BOUNDARY, "").strip()
        if not text:
            current_pieces.clear()
            return
        words.append(
            TimedWord(
                text=text,
                start_sec=start_sec,
                end_sec=end_sec,
                start_frame=start_frame,
                end_frame=end_frame,
            )
        )
        current_pieces.clear()

    for tok in tokens:
        piece = tok.text
        starts_word = piece.startswith(WORD_BOUNDARY) or not current_pieces
        if starts_word and current_pieces:
            flush()
        if not current_pieces:
            start_frame = tok.frame
            start_sec = tok.time_sec
        current_pieces.append(piece)
        end_frame = tok.frame
        end_sec = tok.time_sec + frame_shift_sec
    flush()
    return words


class CommitPolicy:
    """Stable-prefix commit over the current word sequence."""

    def __init__(self) -> None:
        self._committed_count = 0
        self._committed: list[TimedWord] = []

    def reset(self) -> None:
        self._committed_count = 0
        self._committed = []

    @property
    def committed(self) -> list[TimedWord]:
        return list(self._committed)

    def update(self, words: list[TimedWord], close_open_word: bool) -> CommitSnapshot:
        newly: list[TimedWord] = []
        if len(words) < self._committed_count:
            # A later token regrouped the committed prefix. Keep the committed
            # words and treat any extra tail as partial.
            tail = words[self._committed_count :] if len(words) > self._committed_count else []
            return CommitSnapshot(
                committed=list(self._committed),
                partial=list(tail),
                newly_committed=[],
            )
        # Commit every word that is followed by another word.
        stable_upto = len(words) if close_open_word else max(0, len(words) - 1)
        if stable_upto < self._committed_count:
            stable_upto = self._committed_count
        for word in words[self._committed_count : stable_upto]:
            self._committed.append(word)
            newly.append(word)
        self._committed_count = len(self._committed)
        partial = words[self._committed_count :]
        return CommitSnapshot(
            committed=list(self._committed),
            partial=list(partial),
            newly_committed=newly,
        )


def is_prefix_extension(previous: str, current: str) -> bool:
    """True when ``current`` only appends to ``previous`` (including equality)."""
    return current.startswith(previous)


def flicker_events(partial_history: list[str]) -> int:
    """Count partial updates that rewrite earlier partial text.

    A rewrite is an update where the new partial string is not a prefix
    extension of the previous partial string. Growth such as ``yel`` ->
    ``yellow`` is not a rewrite.     The history should contain the full visible
    hypothesis, committed prefix plus partial suffix. Committing a word and
    then growing the next one is a prefix extension, not a rewrite.
    """
    rewrites = 0
    prev = ""
    for text in partial_history:
        if prev and not is_prefix_extension(prev, text):
            rewrites += 1
        prev = text
    return rewrites
