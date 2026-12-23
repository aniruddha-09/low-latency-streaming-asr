"""Reproducible LibriSpeech benchmark: WER, RTF, and finalization latency."""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from low_latency_streaming_asr.audio import chunk_duration_samples, iter_chunks, load_audio
from low_latency_streaming_asr.metrics import (
    finalization_latencies,
    first_partial_latency,
    partial_rewrite_rate,
    reference_words_from_hypothesis,
    summarize_latencies,
)
from low_latency_streaming_asr.model import LOOKAHEAD_CHOICES, StreamingTransducer
from low_latency_streaming_asr.session import StreamingSession, transcribe_offline
from low_latency_streaming_asr.text import wer


def hardware_report() -> dict:
    cpu_model = platform.processor() or "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    cores = os.cpu_count()
    return {
        "cpu_model": cpu_model,
        "logical_cpus": cores,
        "platform": platform.platform(),
        "python": platform.python_version(),
    }


def list_librispeech(split_dir: Path) -> list[tuple[str, Path, str]]:
    items: list[tuple[str, Path, str]] = []
    for trans in sorted(split_dir.rglob("*.trans.txt")):
        for line in trans.read_text(encoding="utf-8").splitlines():
            utt_id, text = line.split(" ", 1)
            flac = trans.parent / f"{utt_id}.flac"
            wav = trans.parent / f"{utt_id}.wav"
            audio = flac if flac.is_file() else wav
            if not audio.is_file():
                raise FileNotFoundError(audio)
            items.append((utt_id, audio, text))
    items.sort(key=lambda row: row[0])
    return items


def select_subset(
    items: list[tuple[str, Path, str]], max_utts: int | None, seed: int
) -> list[tuple[str, Path, str]]:
    if max_utts is None or max_utts <= 0 or max_utts >= len(items):
        return items
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(items), size=max_utts, replace=False))
    return [items[int(i)] for i in idx]


def _stream_once(
    model: StreamingTransducer,
    audio: np.ndarray,
    chunk_ms: float,
    paced: bool,
) -> tuple[StreamingSession, float, list[tuple[float, str]]]:
    session = StreamingSession(model)
    chunk = chunk_duration_samples(16000, chunk_ms)
    events: list[tuple[float, str]] = []
    t0 = time.perf_counter()
    fed = 0.0
    for piece in iter_chunks(audio, chunk):
        if paced:
            target = fed + len(piece) / 16000.0
            delay = target - (time.perf_counter() - t0)
            if delay > 0:
                time.sleep(delay)
        hyp = session.feed_audio(piece)
        fed += len(piece) / 16000.0
        events.append((hyp.audio_time_sec, hyp.text))
    hyp = session.finish()
    wall = time.perf_counter() - t0
    events.append((hyp.audio_time_sec, hyp.text))
    return session, wall, events


def evaluate_config(
    model: StreamingTransducer,
    items: list[tuple[str, Path, str]],
    chunk_ms: float,
    paced_latency: bool,
    latency_ids: set[str],
    offline_ids: set[str] | None = None,
) -> dict:
    stream_errors = 0
    stream_ref_words = 0
    offline_errors = 0
    offline_ref_words = 0
    audio_sec = 0.0
    stream_wall = 0.0
    offline_wall = 0.0
    agree = 0
    offline_count = 0
    offline_audio = 0.0
    audio_latencies: list[float] = []
    wall_latencies: list[float] = []
    first_partials: list[float] = []
    rewrite_rates: list[float] = []
    rows = []

    for utt_id, path, ref in items:
        audio = load_audio(path)
        duration = len(audio) / 16000.0
        session, wall, events = _stream_once(model, audio, chunk_ms, paced=False)
        hyp_text = session.final().committed_text
        score = wer(ref, hyp_text)
        stream_errors += int(score["errors"])
        stream_ref_words += int(score["ref_words"])
        audio_sec += duration
        stream_wall += wall

        run_offline = offline_ids is None or utt_id in offline_ids
        if run_offline:
            offline_count += 1
            offline_audio += duration
            t0 = time.perf_counter()
            offline = transcribe_offline(model, audio)
            offline_wall += time.perf_counter() - t0
            off_score = wer(ref, offline.committed_text)
            offline_errors += int(off_score["errors"])
            offline_ref_words += int(off_score["ref_words"])
            if hyp_text == offline.committed_text:
                agree += 1
            ref_words = reference_words_from_hypothesis(offline.words)
            offline_text = offline.committed_text
        else:
            # Same graph, same chunking: the streaming finish text is the
            # full-utterance text. Timestamps still come from this decode.
            ref_words = reference_words_from_hypothesis(session.finish().words)
            offline_text = hyp_text

        lat_audio = finalization_latencies(ref_words, session.final().words, clock="audio")
        audio_latencies.extend(item.latency_sec for item in lat_audio)
        fp = first_partial_latency(events)
        if fp is not None:
            first_partials.append(fp)
        rewrite_rates.append(float(partial_rewrite_rate(session.partial_history)["rewrite_rate"]))

        paced_row = None
        if paced_latency and utt_id in latency_ids:
            paced_session, paced_wall, paced_events = _stream_once(
                model, audio, chunk_ms, paced=True
            )
            lat_wall = finalization_latencies(
                ref_words, paced_session.final().words, clock="wall"
            )
            wall_latencies.extend(item.latency_sec for item in lat_wall)
            paced_row = {
                "wall_sec": paced_wall,
                "text": paced_session.final().committed_text,
                "finalization_wall_p50": summarize_latencies(
                    [x.latency_sec for x in lat_wall]
                )["p50"],
                "first_partial_wall": first_partial_latency(
                    [(t, txt) for t, txt in paced_events]
                ),
            }

        rows.append(
            {
                "utt_id": utt_id,
                "ref": ref,
                "stream": hyp_text,
                "offline": offline_text,
                "stream_wer": score["wer"],
                "duration_sec": duration,
                "stream_wall_sec": wall,
                "paced": paced_row,
            }
        )
        print(
            f"{utt_id} stream_wer={score['wer']:.3f} rtf={wall / duration:.3f}",
            flush=True,
        )

    n = max(1, len(items))
    return {
        "lookahead_ms": model.meta.lookahead_ms,
        "chunk_ms": model.meta.chunk_ms,
        "utterances": len(items),
        "audio_sec": audio_sec,
        "streaming": {
            "wer": stream_errors / max(1, stream_ref_words),
            "errors": stream_errors,
            "ref_words": stream_ref_words,
            "rtf": stream_wall / audio_sec if audio_sec else None,
            "wall_sec": stream_wall,
        },
        "offline": {
            "wer": offline_errors / max(1, offline_ref_words),
            "errors": offline_errors,
            "ref_words": offline_ref_words,
            "rtf": offline_wall / offline_audio if offline_audio else None,
            "wall_sec": offline_wall,
            "utterances": offline_count,
            "exact_match_with_streaming": agree / max(1, offline_count),
        },
        "finalization_audio_sec": summarize_latencies(audio_latencies),
        "finalization_wall_sec": summarize_latencies(wall_latencies),
        "first_partial_audio_sec": summarize_latencies(first_partials),
        "partial_rewrite_rate_mean": float(np.mean(rewrite_rates)) if rewrite_rates else None,
        "rows": rows,
    }


def plot_tradeoff(results: list[dict], png_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    xs = []
    ys = []
    for row in results:
        lat = row["finalization_audio_sec"]["p50"]
        wer_pct = 100.0 * row["streaming"]["wer"]
        if lat is None:
            continue
        xs.append(lat * 1000.0)
        ys.append(wer_pct)
        ax.scatter([lat * 1000.0], [wer_pct], s=48)
        ax.annotate(
            f"{row['lookahead_ms']} ms lookahead",
            (lat * 1000.0, wer_pct),
            textcoords="offset points",
            xytext=(6, 6),
        )
    if xs:
        order = np.argsort(xs)
        ax.plot(np.asarray(xs)[order], np.asarray(ys)[order], linewidth=1)
    ax.axvline(500.0, linestyle="--", linewidth=1, label="500 ms")
    ax.set_xlabel("Finalization latency p50 (ms, audio clock)")
    ax.set_ylabel("Streaming WER (%)")
    ax.set_title("Latency versus WER")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=140)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--libri-dir", type=Path, required=True)
    parser.add_argument("--lookahead-ms", type=int, nargs="+", default=list(LOOKAHEAD_CHOICES))
    parser.add_argument("--model-root", type=Path, default=Path("models"))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--chunk-ms", type=float, default=20.0)
    parser.add_argument("--max-utts", type=int, default=0, help="0 means the full split.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--latency-utts", type=int, default=40)
    parser.add_argument("--paced-latency", action="store_true")
    parser.add_argument(
        "--offline-utts",
        type=int,
        default=0,
        help="Utterances that also get a full-utterance offline decode. 0 means every scored utterance.",
    )
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--chart", type=Path, default=None)
    parser.add_argument("--split-name", default="")
    args = parser.parse_args(argv)

    items = list_librispeech(args.libri_dir)
    chosen = select_subset(items, args.max_utts or None, args.seed)
    latency_pool = select_subset(chosen, args.latency_utts, args.seed + 1)
    latency_ids = {utt for utt, _, _ in latency_pool}
    offline_pool = select_subset(chosen, args.offline_utts or None, args.seed + 2)
    offline_ids = {utt for utt, _, _ in offline_pool}

    report = {
        "hardware": hardware_report(),
        "split": args.split_name or str(args.libri_dir),
        "split_utterances_available": len(items),
        "utterances_scored": len(chosen),
        "subset_seed": args.seed,
        "subset_is_full": len(chosen) == len(items),
        "feed_chunk_ms": args.chunk_ms,
        "threads": args.threads,
        "latency_reference": (
            "Word end times come from the same model's full-utterance decode. "
            "A token timestamp is its encoder frame index times 80 ms; a word "
            "ends one frame after its last token. Finalization latency is the "
            "commit time minus that reference end. Audio-clock commit time is "
            "the amount of user audio received when the word became final. "
            "Wall-clock commit time is measured only on the paced subset, from "
            "the start of simulated real-time playback."
        ),
        "paced_latency_utterances": sorted(latency_ids) if args.paced_latency else [],
        "offline_utterances": sorted(offline_ids),
        "blank_commit_frames": 7,
        "configs": [],
    }

    for lookahead in args.lookahead_ms:
        model = StreamingTransducer.from_pretrained(
            lookahead_ms=lookahead,
            model_root=args.model_root,
            threads=args.threads,
        )
        print(f"=== lookahead {lookahead} ms, {len(chosen)} utterances", flush=True)
        config_result = evaluate_config(
            model,
            chosen,
            chunk_ms=args.chunk_ms,
            paced_latency=args.paced_latency,
            latency_ids=latency_ids,
            offline_ids=offline_ids,
        )
        # Drop per-utterance rows from the summary chart input; keep them in JSON.
        report["configs"].append(config_result)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.chart:
        plot_tradeoff(report["configs"], args.chart)
    print(f"wrote {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
