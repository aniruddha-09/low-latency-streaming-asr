#!/usr/bin/env python3
"""Download LibriSpeech test-clean and/or test-other from OpenSLR."""

from __future__ import annotations

import argparse
import sys
import tarfile
import urllib.request
from pathlib import Path

# www.openslr.org sometimes returns 503. The ELDA mirror serves the same archives.
URLS = {
    "test-clean": "https://openslr.elda.org/resources/12/test-clean.tar.gz",
    "test-other": "https://openslr.elda.org/resources/12/test-other.tar.gz",
}


def download_split(split: str, data_dir: Path) -> Path:
    url = URLS[split]
    archive = data_dir / f"{split}.tar.gz"
    extracted = data_dir / "LibriSpeech" / split
    if extracted.is_dir() and any(extracted.rglob("*.flac")):
        print(f"already present: {extracted}")
        return extracted
    data_dir.mkdir(parents=True, exist_ok=True)
    if not archive.is_file():
        print(f"downloading {url}", flush=True)
        tmp = archive.with_suffix(archive.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(archive)
    print(f"extracting {archive}", flush=True)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(data_dir, filter="data")
    if not extracted.is_dir():
        raise SystemExit(f"expected {extracted} after extract")
    return extracted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=["test-clean"], choices=sorted(URLS))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args(argv)
    for split in args.splits:
        download_split(split, args.data_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
