"""ONNX Runtime cache-aware streaming transducer.

The encoder consumes a fixed window of log-mel frames and returns the next
encoder cache. The prediction network and joiner run greedy RNNT decoding.
Encoder calls use ONNX Runtime ``session.run``. IOBinding is left unused:
on this graph the encoder outputs change shape with the cache, and the
measured encoder time is already well under the chunk duration.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from low_latency_streaming_asr.cache import (
    DecoderCache,
    DecoderCacheSpec,
    EncoderCache,
    EncoderCacheSpec,
)
from low_latency_streaming_asr.commit import Token

LOOKAHEAD_CHOICES = (80, 480, 1040)
ENCODER_FRAME_SEC = 0.08
MAX_SYMBOLS_PER_FRAME = 10


def default_model_dir(lookahead_ms: int, root: Path | None = None) -> Path:
    base = root if root is not None else Path("models")
    return base / f"fastconformer-transducer-{lookahead_ms}ms-int8"


def _session(path: Path, threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(threads))
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


@dataclass(frozen=True)
class ModelMetadata:
    window_size: int
    chunk_shift: int
    vocab_size: int
    blank_id: int
    subsampling_factor: int
    normalize_type: str
    lookahead_ms: int
    chunk_ms: int


class StreamingTransducer:
    """One loaded streaming model. Sessions are cheap views over this object."""

    def __init__(
        self,
        model_dir: str | Path,
        threads: int = 2,
        lookahead_ms: int | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.threads = threads
        encoder_path = self.model_dir / "encoder.int8.onnx"
        decoder_path = self.model_dir / "decoder.int8.onnx"
        joiner_path = self.model_dir / "joiner.int8.onnx"
        tokens_path = self.model_dir / "tokens.txt"
        for path in (encoder_path, decoder_path, joiner_path, tokens_path):
            if not path.is_file():
                raise FileNotFoundError(
                    f"missing {path}. Run: python scripts/download_models.py"
                )
        self.encoder = _session(encoder_path, threads)
        self.decoder = _session(decoder_path, threads)
        self.joiner = _session(joiner_path, threads)
        meta = self.encoder.get_modelmeta().custom_metadata_map
        self.id_to_token = _load_tokens(tokens_path)
        blank_id = len(self.id_to_token) - 1
        vocab_size = int(meta["vocab_size"]) + 1  # metadata excludes blank
        if vocab_size != len(self.id_to_token):
            raise RuntimeError(
                f"tokens.txt has {len(self.id_to_token)} entries, "
                f"encoder vocab_size+blank is {vocab_size}"
            )
        chunk_shift = int(meta["chunk_shift"])
        window_size = int(meta["window_size"])
        inferred_lookahead = lookahead_ms
        if inferred_lookahead is None:
            # chunk_shift is in 10 ms mel frames; encoder step is 80 ms, and
            # lookahead = chunk duration - 80 ms.
            inferred_lookahead = chunk_shift * 10 - 80
        self.meta = ModelMetadata(
            window_size=window_size,
            chunk_shift=chunk_shift,
            vocab_size=vocab_size,
            blank_id=blank_id,
            subsampling_factor=int(meta["subsampling_factor"]),
            normalize_type=meta.get("normalize_type", ""),
            lookahead_ms=int(inferred_lookahead),
            chunk_ms=chunk_shift * 10,
        )
        if self.meta.normalize_type not in ("", "NA"):
            raise RuntimeError(
                f"normalize_type={self.meta.normalize_type!r} is not supported; "
                "this runtime expects a causal frontend with no utterance norm"
            )
        self.encoder_cache_spec = EncoderCacheSpec(
            layers=int(meta["cache_last_channel_dim1"]),
            channel_frames=int(meta["cache_last_channel_dim2"]),
            d_model=int(meta["cache_last_channel_dim3"]),
            conv_context=int(meta["cache_last_time_dim3"]),
        )
        self.decoder_cache_spec = DecoderCacheSpec(
            layers=int(meta["pred_rnn_layers"]),
            hidden=int(meta["pred_hidden"]),
        )
        self._enc_in = [i.name for i in self.encoder.get_inputs()]
        self._enc_out = [o.name for o in self.encoder.get_outputs()]
        self._dec_in = [i.name for i in self.decoder.get_inputs()]
        self._joiner_in = [i.name for i in self.joiner.get_inputs()]

    @classmethod
    def from_pretrained(
        cls,
        lookahead_ms: int = 80,
        model_root: str | Path = "models",
        threads: int = 2,
    ) -> "StreamingTransducer":
        if lookahead_ms not in LOOKAHEAD_CHOICES:
            raise ValueError(f"lookahead_ms must be one of {LOOKAHEAD_CHOICES}")
        return cls(
            default_model_dir(lookahead_ms, Path(model_root)),
            threads=threads,
            lookahead_ms=lookahead_ms,
        )

    def new_encoder_cache(self) -> EncoderCache:
        return EncoderCache(self.encoder_cache_spec)

    def new_decoder_cache(self) -> DecoderCache:
        cache = DecoderCache(self.decoder_cache_spec)
        self._prime_decoder(cache)
        return cache

    def _prime_decoder(self, cache: DecoderCache) -> None:
        output, state0, state1 = self.run_decoder(
            self.meta.blank_id, cache.state0, cache.state1
        )
        cache.update(state0, state1, output, self.meta.blank_id)

    def run_encoder(self, features: np.ndarray, cache: EncoderCache) -> np.ndarray:
        """Run one encoder chunk.

        ``features`` is ``(window_size, 80)``. Returns encoder output
        ``(1, dim, T)`` and updates ``cache`` in place.
        """
        if features.shape != (self.meta.window_size, 80):
            raise ValueError(
                f"expected features {(self.meta.window_size, 80)}, got {features.shape}"
            )
        audio = np.ascontiguousarray(features.T[None, :, :], dtype=np.float32)
        length = np.array([self.meta.window_size], dtype=np.int64)
        feeds = {
            self._enc_in[0]: audio,
            self._enc_in[1]: length,
            self._enc_in[2]: cache.channel,
            self._enc_in[3]: cache.time,
            self._enc_in[4]: cache.channel_len,
        }
        outputs = self.encoder.run(self._enc_out, feeds)
        encoded, _enc_len, channel, time, channel_len = outputs
        cache.update(channel, time, channel_len)
        return np.asarray(encoded, dtype=np.float32)

    def run_decoder(
        self, token: int, state0: np.ndarray, state1: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        feeds = {
            self._dec_in[0]: np.array([[token]], dtype=np.int32),
            self._dec_in[1]: np.array([1], dtype=np.int32),
            self._dec_in[2]: state0,
            self._dec_in[3]: state1,
        }
        outputs = self.decoder.run(None, feeds)
        # outputs: decoder_out, length, state0, state1
        return (
            np.asarray(outputs[0], dtype=np.float32),
            np.asarray(outputs[2], dtype=np.float32),
            np.asarray(outputs[3], dtype=np.float32),
        )

    def run_joiner(self, encoder_frame: np.ndarray, decoder_out: np.ndarray) -> np.ndarray:
        feeds = {
            self._joiner_in[0]: encoder_frame,
            self._joiner_in[1]: decoder_out,
        }
        logit = self.joiner.run(None, feeds)[0]
        return np.asarray(logit, dtype=np.float32).reshape(-1)

    def decode_chunk(
        self,
        encoded: np.ndarray,
        decoder_cache: DecoderCache,
        frame_offset: int,
    ) -> tuple[list[Token], int]:
        """Greedy RNNT over one encoder chunk.

        Returns emitted tokens and the number of trailing blank frames after
        the last emitted token in this chunk. ``frame_offset`` is the encoder
        frame index of ``encoded[:, :, 0]``.
        """
        if decoder_cache.output is None:
            self._prime_decoder(decoder_cache)
        tokens: list[Token] = []
        trailing = 0
        time_steps = int(encoded.shape[2])
        for t in range(time_steps):
            frame = encoded[:, :, t : t + 1]
            emitted_here = False
            for _ in range(MAX_SYMBOLS_PER_FRAME):
                logit = self.run_joiner(frame, decoder_cache.output)
                token_id = int(np.argmax(logit))
                if token_id == self.meta.blank_id:
                    break
                emitted_here = True
                frame_index = frame_offset + t
                tokens.append(
                    Token(
                        text=self.id_to_token[token_id],
                        frame=frame_index,
                        time_sec=frame_index * ENCODER_FRAME_SEC,
                    )
                )
                output, state0, state1 = self.run_decoder(
                    token_id, decoder_cache.state0, decoder_cache.state1
                )
                decoder_cache.update(state0, state1, output, token_id)
            if emitted_here:
                trailing = 0
            else:
                trailing += 1
        return tokens, trailing


def _load_tokens(path: Path) -> dict[int, str]:
    table: dict[int, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line:
                continue
            token, idx = line.rsplit(" ", 1)
            table[int(idx)] = token
    if not table:
        raise RuntimeError(f"no tokens in {path}")
    return table
