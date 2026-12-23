# low-latency-streaming-asr

CPU streaming speech recognition aimed at **word finalization under 500 ms**, with a measured latency-versus-WER curve.

FROST-ASR showed that a frozen Parakeet-TDT-0.6B-v2 encoder can be turned into a state-cached streaming recognizer on CPU, at about 2.5–3.2% WER on LibriSpeech and several times faster than real time. Its own README places that system in a 2–3 s trailing-lag tier and says it is not suitable for sub-500 ms voice agents. The missing piece is not another offline accuracy point. It is the time from the end of a spoken word until that word is committed as final text.

This repository attacks that gap with a model that was trained for streaming: NVIDIA's cache-aware FastConformer transducer, exported to int8 ONNX and run with ONNX Runtime on CPU. The runtime keeps encoder and decoder caches, emits partial words as soon as tokens arrive, and commits a word when the next word starts or when trailing blanks show the open word has ended.

## Headline results

Measured on the full LibriSpeech `test-clean` split: **2,620 utterances, 5.403 hours**. Hardware: **Intel Xeon Processor, 4 cores**, Linux, ONNX Runtime CPU with **2 threads**. No GPU.

Streaming WER is the final committed transcript after the utterance ends. Real-time factor is unpaced wall time divided by audio duration. Finalization latency is defined in [How latency is measured](#how-latency-is-measured). The audio-clock percentiles use every matched word on the full split. The wall-clock percentiles use a fixed paced subset of 32 utterances.

| Lookahead | Chunk | Streaming WER | RTF | Finalization p50 / p90 / p99, audio clock | Finalization p50 / p90 / p99, paced wall clock | First partial p50 |
|---|---:|---:|---:|---:|---:|---:|
| 80 ms | 160 ms | 2.83% (1,486 / 52,576) | 0.183 | 340 / 580 / 740 ms | 376 / 540 / 772 ms | 900 ms |
| 480 ms | 560 ms | 2.66% (1,401 / 52,576) | 0.078 | 580 / 820 / 1,060 ms | 620 / 867 / 1,104 ms | 1,220 ms |
| 1,040 ms | 1,120 ms | 2.34% (1,231 / 52,576) | 0.054 | 820 / 1,300 / 1,620 ms | 882 / 1,366 / 1,607 ms | 1,220 ms |

The 80 ms configuration is the only one whose **median** finalization latency is under 500 ms. Its **p90 is above 500 ms**: 580 ms on the audio clock over the full split, and 540 ms on the paced wall clock. The 480 ms and 1,040 ms configurations miss 500 ms already at the median.

Same-model full-utterance decode, on a fixed 200-utterance subset of `test-clean` (seed 2):

| Lookahead | Offline WER on the 200-utterance subset | Streaming WER on the same 200 utterances | Exact transcript match |
|---|---:|---:|---:|
| 80 ms | 3.03% (132 / 4,353) | 3.03% | 200 / 200 |
| 480 ms | 2.83% (123 / 4,353) | 2.83% | 200 / 200 |
| 1,040 ms | 2.50% (109 / 4,353) | 2.50% | 200 / 200 |

The subset is harder than the full split, so its WER is not comparable to the full-split column. On that subset, streaming and the full-utterance decode produced identical text for every utterance. These cache-aware exports are the streaming graph; the full-utterance baseline feeds the whole waveform through the same chunked graph and then flushes the tail.

Partial-word rewrite rate on `test-clean` was **0.0** for all three configurations. Committed text only grows. The visible hypothesis can still extend an unfinished word (`yel` → `yellow`); that growth is not counted as a rewrite.

![Latency versus WER on LibriSpeech test-clean](results/latency_vs_wer_test_clean.png)

Shorter lookahead lowers median finalization latency and raises WER. The dashed line is 500 ms.

### LibriSpeech test-other

Full `test-other`: **2,939 utterances, 5.342 hours**, same machine and the same 2-thread setting.

| Lookahead | Streaming WER | RTF | Finalization p50 / p90 / p99, audio clock | Finalization p50 / p90 / p99, paced wall clock | First partial p50 |
|---|---:|---:|---:|---:|---:|
| 80 ms | 6.90% (3,611 / 52,343) | 0.196 | 340 / 500 / 740 ms | 377 / 617 / 773 ms | 1,060 ms |
| 480 ms | 6.39% (3,344 / 52,343) | 0.080 | 580 / 820 / 1,060 ms | 626 / 881 / 1,109 ms | 1,220 ms |
| 1,040 ms | 5.79% (3,032 / 52,343) | 0.055 | 820 / 1,300 / 1,620 ms | 887 / 1,433 / 1,671 ms | 1,220 ms |

On `test-other`, the 80 ms audio-clock p90 is **500 ms**, which is not under 500 ms. The paced wall-clock p90 is **617 ms**, above 500 ms. The 480 ms and 1,040 ms medians are above 500 ms, as on `test-clean`.

On a fixed 200-utterance subset, streaming text matched the full-utterance decode on 200 / 200 utterances for every lookahead. Subset WER was 6.94%, 6.07%, and 5.66% for 80 ms, 480 ms, and 1,040 ms. Rewrite rate was 0.0.

![Latency versus WER on LibriSpeech test-other](results/latency_vs_wer_test_other.png)

## How latency is measured

Reference word times come from the same model's full-utterance decode, not from a separate forced aligner. A token timestamp is its encoder-frame index times 80 ms. A word ends one encoder frame after its last token.

During streaming, a word becomes final when the commit policy closes it. Two clocks are recorded:

- **Audio clock.** The commit time is the amount of user audio received when the word became final. Finalization latency is that commit time minus the reference word-end time. This is the algorithmic delay: lookahead, chunking, and the wait to decide the word is finished. It does not include playback pacing.
- **Paced wall clock.** The same utterances are replayed in simulated real time, 20 ms of audio at a time. The commit time is seconds since playback started. Finalization latency is that wall time minus the reference word-end time, so compute delay is included.

Only exact word matches in a Levenshtein alignment between the reference words and the committed words are scored. Substitutions are left out of the latency percentiles.

**First-partial latency** is the audio time at which the hypothesis first becomes non-empty, measured from the start of the utterance. It includes leading silence in the LibriSpeech file.

**Rewrite rate** is the fraction of hypothesis updates whose visible text is not a prefix extension of the previous visible text.

The machine used for these runs reports its CPU as `Intel(R) Xeon(R) Processor` with 4 cores. The harness records that string from `/proc/cpuinfo`.

## Architecture

```mermaid
flowchart LR
  audio[16 kHz mono audio] --> feat[Streaming log-mel<br/>80 bins, 10 ms hop]
  feat --> win[Chunk window<br/>lookahead plus 80 ms]
  win --> enc[int8 cache-aware encoder<br/>ONNX Runtime CPU]
  enc --> cache[Encoder caches<br/>attention and convolution]
  cache --> enc
  enc --> rnnt[Greedy RNNT<br/>decoder and joiner]
  rnnt --> words[Token to word grouping]
  words --> commit[Commit policy<br/>next word or trailing blanks]
  vad[Energy and blank endpoint] --> commit
  commit --> partial[Partial hypothesis]
  commit --> final[Committed words]
```

The encoder consumes a fixed window of log-mel frames and returns the next attention and convolution caches. The window is the chunk shift plus a short pre-encode overlap. For the 80 ms model the chunk shift is 160 ms. Greedy transducer decoding emits each token once. Words are grouped on the SentencePiece boundary marker. Every word except the last is committed when the next word begins. The open word is also committed after 7 encoder frames with no new token. On 120 `test-clean` utterances the longest gap inside a word was 6 frames, so 7 frames is a measured margin rather than a guess. An energy endpointer can close the open word earlier when trailing silence and trailing blanks agree.

Feature extraction uses a causal librosa-style filterbank: 16 kHz, 25 ms Hann window, 10 ms hop, 80 mel bins, no dither. These exports set `normalize_type` to empty, so there is no utterance-level mean and variance step.

## Quick start

Python 3.11 or newer. CPU only.

```bash
python3 -m pip install -e ".[dev]"
python3 scripts/download_models.py
```

The download script fetches the int8 ONNX exports of:

- `stt_en_fastconformer_hybrid_large_streaming_80ms`
- `stt_en_fastconformer_hybrid_large_streaming_480ms`
- `stt_en_fastconformer_hybrid_large_streaming_1040ms`

Those NVIDIA checkpoints are CC-BY-4.0. The ONNX export and dynamic int8 quantization are from the sherpa-onnx project. Weights are not stored in this repository.

### Python API

```python
import numpy as np
import soundfile as sf
from low_latency_streaming_asr import StreamingSession, StreamingTransducer

audio, sr = sf.read("audio_16k.wav", dtype="float32")
assert sr == 16000

model = StreamingTransducer.from_pretrained(lookahead_ms=80, threads=2)
session = StreamingSession(model)
session.feed_audio(np.asarray(audio, dtype=np.float32))
print(session.partial().text)       # committed words plus the open word
print(session.final().committed_text)
session.finish()
print(session.final().committed_text)
```

`feed_audio` accepts 16 kHz mono float32 samples. `partial()` returns committed text plus the unstable suffix. `final()` returns committed words only.

### CLI

```bash
python3 -m low_latency_streaming_asr transcribe audio.wav --realtime --lookahead-ms 80
```

`--realtime` sleeps so the file is fed at playback speed and prints partial and final updates as they happen.

### Demo server

```bash
python3 -m low_latency_streaming_asr serve --port 8765 --lookahead-ms 80
```

Open `http://127.0.0.1:8765/`. The page captures the microphone, resamples to 16 kHz in the browser, and sends float32 PCM over a WebSocket. Committed words stay fixed; the gray suffix is the open word.

## Reproduce the benchmarks

```bash
python3 scripts/download_models.py
python3 scripts/download_librispeech.py --splits test-clean test-other

PYTHONPATH=src python3 -m low_latency_streaming_asr.bench \
  --libri-dir data/LibriSpeech/test-clean \
  --lookahead-ms 80 480 1040 \
  --threads 2 \
  --latency-utts 32 \
  --offline-utts 200 \
  --paced-latency \
  --seed 0 \
  --split-name test-clean \
  --out-json results/librispeech_test_clean.json \
  --chart results/latency_vs_wer_test_clean.png
```

The same command with `--libri-dir data/LibriSpeech/test-other`, `--split-name test-other`, and the matching output paths reproduces `test-other`.

Committed summaries are `results/librispeech_test_clean_summary.json` and `results/librispeech_test_other_summary.json`. The per-utterance JSON is written by the harness and is not committed.

WER uses lowercase text with punctuation removed. LibriSpeech references are already uppercase and unpunctuated; the model emits lowercase words.

## Tests

```bash
python3 -m pytest -m "not model"
```

The fast tests cover the commit policy, ring buffer, cache tensors, audio chunking, endpointing, feature streaming, and latency metrics. Model tests run when `models/` is present:

```bash
python3 -m pytest -m model
```

They check that feeding 20 ms chunks matches feeding the whole waveform, and that the streaming final transcript matches the full-utterance decode. GitHub Actions runs the fast tests only.

## Commit-policy experiment

After the full-split runs, three commit settings were measured on a fixed 80-utterance subset of `test-clean` (seed 0, 80 ms lookahead). This subset is not the headline result. Final transcripts matched the full-utterance decode on all 80 utterances for every setting, and subset WER stayed 2.79%.

| Setting | Finalization p50 / p90 / p99, audio clock |
|---|---:|
| Default: commit the open word after 7 blank frames | 340 / 514 / 740 ms |
| Commit after 6 blank frames | 340 / 514 / 660 ms |
| Default blanks, endpoint silence 240 ms and 3 blank frames | 340 / 500 / 740 ms |

Shortening the blank wait from 7 frames to 6 frames did not move p50 or p90 on this subset. The faster endpoint brought subset p90 to 500 ms, which is still not under 500 ms, and it was not remeasured on the full splits. The default remains 7 blank frames. The subset numbers are in `results/experiment_blank_commit_subset.json`.

## Limitations

- **The 500 ms target is only partly met.** On full `test-clean`, the 80 ms configuration has audio-clock finalization p50 = 340 ms, which is under 500 ms, and **p90 = 580 ms, which is above 500 ms**. The paced wall-clock p90 on 32 utterances is 540 ms, also above 500 ms. p99 is 740 ms on the audio clock. On full `test-other`, the same configuration has audio-clock p90 = 500 ms and paced wall-clock p90 = 617 ms. A voice agent that needs the slow tail, not just the median, under 500 ms is not served by these measurements.
- Longer lookahead improves WER and misses the latency target at the median: 580 ms at 480 ms lookahead, and 820 ms at 1,040 ms lookahead.
- This 114M streaming model is less accurate than a 0.6B offline Parakeet run as a high-lag streaming system. On this machine the 80 ms configuration measured 2.83% WER on full `test-clean`. That is the cost of the shorter lookahead, not a claim against FROST-ASR's reported numbers, which were measured on different hardware with a different model.
- The full-utterance baseline uses the same cache-aware chunked graph. It is not an unconstrained offline encoder with full right context.
- Word-end references are the model's own encoder timestamps. They are not human forced alignments. A systematic timestamp bias would move every latency by the same kind of offset.
- The blank-commit threshold of 7 frames was chosen from intra-word gaps on 120 `test-clean` utterances, where the longest gap was 6 frames. A longer pause inside a word on other audio could commit that word too early.
- First partial text arrives at a median of 900 ms from the start of the file on the 80 ms configuration. That figure includes leading silence and the time to finish the first word, so it is not the delay after speech onset.
- The models are English, lowercase, and unpunctuated. There is no language model and no inverse text normalization.
- LibriSpeech is read speech. Meeting audio, accents outside the training mix, and far-field microphones were not measured here.
- int8 ONNX is the only runtime measured. float32 exports were not benchmarked.
- The CPU string exposed by this virtual machine is the generic `Intel(R) Xeon(R) Processor`. Core count is 4.

## Related work

- [FROST-ASR](https://github.com/Keshav-63/frost-asr) converts Parakeet-TDT-0.6B-v2 to training-free state-cached streaming on CPU and reports strong LibriSpeech WER with about 2–3 s of trailing lag. This project cites that system as the accuracy-oriented baseline whose latency tier it does not try to match. No FROST-ASR code is used here.
- NVIDIA cache-aware streaming FastConformer, Noroozi et al., [Stateful Conformer with Cache-based Inference for Streaming Automatic Speech Recognition](https://arxiv.org/abs/2312.17279). The checkpoints used here are the hybrid large streaming models with 80 ms, 480 ms, and 1,040 ms lookahead.
- [whisper_streaming](https://github.com/ufal/whisper_streaming) and LocalAgreement commit a prefix only after consecutive hypotheses agree. That policy fits models that re-decode a growing buffer. The transducer used here emits each token once, so the commit rule waits for a word boundary or a measured blank gap instead of a second agreeing pass.
- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) publishes the int8 ONNX exports and documents the streaming NeMo transducer tensor layout. This runtime is a separate implementation: feature extraction settings follow the librosa-style frontend those checkpoints expect, and the session, commit policy, endpointing, and latency harness are written for this repository.
