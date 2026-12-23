#!/usr/bin/env python3
"""Download the int8 ONNX streaming FastConformer transducer exports.

The weights are NVIDIA's cache-aware models
``stt_en_fastconformer_hybrid_large_streaming_{80,480,1040}ms`` (CC-BY-4.0),
exported to ONNX and dynamically quantized by the sherpa-onnx project.
This repository does not redistribute the weights.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
import urllib.request
from pathlib import Path

RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"

# lookahead_ms -> archive name. Chunk shift is lookahead + 80 ms.
ARCHIVES = {
    80: "sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8.tar.bz2",
    480: "sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-480ms-int8.tar.bz2",
    1040: "sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-1040ms-int8.tar.bz2",
}

REQUIRED = (
    "encoder.int8.onnx",
    "decoder.int8.onnx",
    "joiner.int8.onnx",
    "tokens.txt",
)


def model_dir(root: Path, lookahead_ms: int) -> Path:
    return root / f"fastconformer-transducer-{lookahead_ms}ms-int8"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url}", flush=True)
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def _extract(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:bz2") as tar:
        tar.extractall(dest, filter="data")
    # Archives contain a single top-level directory. Flatten it.
    children = [p for p in dest.iterdir() if p.name != archive.name]
    nested = [p for p in children if p.is_dir() and (p / "tokens.txt").exists()]
    if len(nested) == 1:
        src = nested[0]
        for item in src.iterdir():
            target = dest / item.name
            if target.exists():
                continue
            item.rename(target)
        src.rmdir()


def ensure_model(root: Path, lookahead_ms: int, cache: Path) -> Path:
    if lookahead_ms not in ARCHIVES:
        raise SystemExit(f"unsupported lookahead {lookahead_ms}; choose from {sorted(ARCHIVES)}")
    dest = model_dir(root, lookahead_ms)
    if all((dest / name).is_file() for name in REQUIRED):
        print(f"already present: {dest}")
        return dest
    archive_name = ARCHIVES[lookahead_ms]
    archive = cache / archive_name
    if not archive.is_file():
        _download(f"{RELEASE}/{archive_name}", archive)
    staging = cache / f"extract-{lookahead_ms}"
    if staging.exists():
        for p in sorted(staging.rglob("*"), reverse=True):
            if p.is_file():
                p.unlink()
            elif p.is_dir():
                p.rmdir()
        staging.rmdir()
    _extract(archive, staging)
    dest.mkdir(parents=True, exist_ok=True)
    # Find the directory that actually holds the ONNX files.
    source = staging
    if not (source / "tokens.txt").is_file():
        matches = list(staging.rglob("tokens.txt"))
        if not matches:
            raise SystemExit(f"tokens.txt missing after extracting {archive}")
        source = matches[0].parent
    for name in REQUIRED:
        src = source / name
        if not src.is_file():
            raise SystemExit(f"{name} missing in {source}")
        target = dest / name
        target.write_bytes(src.read_bytes())
    digest = hashlib.sha256((dest / "encoder.int8.onnx").read_bytes()).hexdigest()
    (dest / "SOURCE.txt").write_text(
        "\n".join(
            [
                f"lookahead_ms: {lookahead_ms}",
                f"archive: {archive_name}",
                f"url: {RELEASE}/{archive_name}",
                "upstream_model: NVIDIA stt_en_fastconformer_hybrid_large_streaming_"
                f"{lookahead_ms}ms",
                "upstream_license: CC-BY-4.0",
                "export: sherpa-onnx (k2-fsa), int8 dynamic quantization",
                f"encoder_sha256: {digest}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"ready: {dest}")
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lookahead-ms",
        type=int,
        nargs="+",
        default=[80, 480, 1040],
        help="Lookahead sizes to download (default: all three).",
    )
    parser.add_argument("--model-root", type=Path, default=Path("models"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/downloads"))
    args = parser.parse_args(argv)
    for lookahead in args.lookahead_ms:
        ensure_model(args.model_root, lookahead, args.cache)
    return 0


if __name__ == "__main__":
    sys.exit(main())
