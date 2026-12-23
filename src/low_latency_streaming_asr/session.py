"""Streaming recognition session: feed audio, read partial and final words."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from low_latency_streaming_asr.commit import CommitPolicy, Token, tokens_to_words
from low_latency_streaming_asr.endpoint import EndpointConfig, Endpointer
from low_latency_streaming_asr.features import SAMPLE_RATE, StreamingLogMel
from low_latency_streaming_asr.model import ENCODER_FRAME_SEC, StreamingTransducer
from low_latency_streaming_asr.ring_buffer import SampleRing


@dataclass
class Word:
    text: str
    start_sec: float
    end_sec: float
    committed: bool
    commit_audio_sec: float | None = None
    commit_wall_sec: float | None = None


@dataclass
class Hypothesis:
    text: str
    committed_text: str
    partial_text: str
    words: list[Word]
    is_final: bool
    audio_time_sec: float
    wall_time_sec: float
    newly_committed: list[Word] = field(default_factory=list)


@dataclass
class SessionConfig:
    endpoint: EndpointConfig = field(default_factory=EndpointConfig)
    # Keep a short tail of raw audio for the energy endpointer.
    ring_seconds: float = 1.0
    # Commit the open word after this many encoder frames with no new token.
    # On 120 LibriSpeech test-clean utterances the longest gap inside a word
    # was 6 frames (480 ms), so 7 frames finalizes a finished word without
    # waiting for the next word to start. None disables the rule.
    blank_commit_frames: int | None = 7


class StreamingSession:
    """One utterance (or one live stream) over a shared ``StreamingTransducer``.

    ``feed_audio`` accepts 16 kHz mono float32 samples. ``partial`` returns
    committed text plus the open word. ``final`` returns committed text only.
    ``finish`` flushes the tail and commits the last word.
    """

    def __init__(
        self,
        model: StreamingTransducer,
        config: SessionConfig | None = None,
    ) -> None:
        self.model = model
        self.config = config or SessionConfig()
        self._t0 = time.perf_counter()
        self.reset()

    def reset(self) -> None:
        self.frontend = StreamingLogMel()
        self.encoder_cache = self.model.new_encoder_cache()
        self.decoder_cache = self.model.new_decoder_cache()
        self.policy = CommitPolicy()
        self.endpointer = Endpointer(self.config.endpoint)
        ring_samples = int(self.config.ring_seconds * SAMPLE_RATE)
        self.ring = SampleRing(max(ring_samples, SAMPLE_RATE // 10))
        self.tokens: list[Token] = []
        self.frame_offset = 0
        self.next_feature_start = 0
        self.trailing_blank_frames = 0
        self.finished = False
        self.user_samples = 0
        self._commit_audio: dict[int, float] = {}
        self._commit_wall: dict[int, float] = {}
        self._last_snapshot_words: list[Word] = []
        self.partial_history: list[str] = []
        self._t0 = time.perf_counter()
        self._hypothesis = self._build_hypothesis(newly=[])

    @property
    def audio_time_sec(self) -> float:
        # Finish-time padding is decoder flush, not audio the user has spoken.
        return self.user_samples / float(SAMPLE_RATE)

    def feed_audio(self, samples: np.ndarray) -> Hypothesis:
        if self.finished:
            raise RuntimeError("session is finished; call reset() to start again")
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if x.size:
            self.user_samples += int(x.size)
            self.ring.write(x)
            self.endpointer.accept_audio(x)
            self.frontend.accept(x)
        self._decode_ready(flush=False)
        close = self.endpointer.should_close_word() or self._blank_closes_word()
        return self._refresh(close_open_word=close)

    def _blank_closes_word(self) -> bool:
        limit = self.config.blank_commit_frames
        if limit is None or not self.tokens:
            return False
        return self.trailing_blank_frames >= limit

    def partial(self) -> Hypothesis:
        return self._hypothesis

    def final(self) -> Hypothesis:
        hyp = self._hypothesis
        return Hypothesis(
            text=hyp.committed_text,
            committed_text=hyp.committed_text,
            partial_text="",
            words=[w for w in hyp.words if w.committed],
            is_final=hyp.is_final,
            audio_time_sec=hyp.audio_time_sec,
            wall_time_sec=hyp.wall_time_sec,
            newly_committed=[],
        )

    def finish(self) -> Hypothesis:
        if not self.finished:
            # A short silence tail lets the last window fill without inventing
            # speech.  The endpointer then closes the open word.
            tail = np.zeros(int(0.32 * SAMPLE_RATE), dtype=np.float32)
            self.frontend.accept(tail)
            self.frontend.finish()
            self._decode_ready(flush=True)
            self.finished = True
        return self._refresh(close_open_word=True)

    def _decode_ready(self, flush: bool) -> None:
        window = self.model.meta.window_size
        shift = self.model.meta.chunk_shift
        while self.frontend.num_frames >= self.next_feature_start + window:
            self._run_window(self.next_feature_start, window)
            self.next_feature_start += shift
            self.frontend.frames.discard_before(self.next_feature_start)
        if flush and self.frontend.num_frames > self.next_feature_start:
            # Zero-pad the last partial window so the tail frames are decoded.
            self._run_window(self.next_feature_start, window)
            self.next_feature_start = self.frontend.num_frames

    def _run_window(self, start: int, window: int) -> None:
        features = self.frontend.frames.window(start, window)
        encoded = self.model.run_encoder(features, self.encoder_cache)
        emitted, trailing = self.model.decode_chunk(
            encoded, self.decoder_cache, self.frame_offset
        )
        self.frame_offset += int(encoded.shape[2])
        if emitted:
            self.tokens.extend(emitted)
            self.trailing_blank_frames = trailing
        else:
            self.trailing_blank_frames += trailing
        self.endpointer.set_trailing_blanks(self.trailing_blank_frames)

    def _refresh(self, close_open_word: bool) -> Hypothesis:
        words = tokens_to_words(self.tokens, frame_shift_sec=ENCODER_FRAME_SEC)
        snap = self.policy.update(words, close_open_word=close_open_word)
        audio_t = self.audio_time_sec
        wall_t = time.perf_counter() - self._t0
        newly_words: list[Word] = []
        for index, timed in enumerate(snap.newly_committed):
            committed_index = len(snap.committed) - len(snap.newly_committed) + index
            self._commit_audio[committed_index] = audio_t
            self._commit_wall[committed_index] = wall_t
            newly_words.append(
                Word(
                    text=timed.text,
                    start_sec=timed.start_sec,
                    end_sec=timed.end_sec,
                    committed=True,
                    commit_audio_sec=audio_t,
                    commit_wall_sec=wall_t,
                )
            )
        self._hypothesis = self._build_hypothesis(newly=newly_words)
        # Full visible text, so committing a word is a prefix extension rather
        # than a rewrite of the partial suffix.
        self.partial_history.append(self._hypothesis.text)
        return self._hypothesis

    def _build_hypothesis(self, newly: list[Word]) -> Hypothesis:
        words = tokens_to_words(self.tokens, frame_shift_sec=ENCODER_FRAME_SEC)
        committed_n = len(self.policy.committed)
        out: list[Word] = []
        for i, timed in enumerate(words):
            committed = i < committed_n
            out.append(
                Word(
                    text=timed.text,
                    start_sec=timed.start_sec,
                    end_sec=timed.end_sec,
                    committed=committed,
                    commit_audio_sec=self._commit_audio.get(i) if committed else None,
                    commit_wall_sec=self._commit_wall.get(i) if committed else None,
                )
            )
        committed_text = " ".join(w.text for w in out if w.committed)
        partial_text = " ".join(w.text for w in out if not w.committed)
        text = " ".join(p for p in (committed_text, partial_text) if p)
        return Hypothesis(
            text=text,
            committed_text=committed_text,
            partial_text=partial_text,
            words=out,
            is_final=self.finished,
            audio_time_sec=self.audio_time_sec,
            wall_time_sec=time.perf_counter() - self._t0,
            newly_committed=newly,
        )


def transcribe_offline(model: StreamingTransducer, audio: np.ndarray) -> Hypothesis:
    """Full-utterance decode on the same cache-aware graph.

    These exports are the streaming graph. Feeding the whole waveform and
    then ``finish()`` is the same-model full-utterance baseline: the encoder
    still walks the audio in its trained chunk and lookahead, which is the
    decode NeMo describes as matching offline inference for this architecture.
    """
    session = StreamingSession(model)
    session.feed_audio(np.asarray(audio, dtype=np.float32))
    return session.finish()
