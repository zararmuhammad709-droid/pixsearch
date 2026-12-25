"""Build PixSearch indexes from the Corel-1K dataset.

Author: Muhammad Zarar

Usage:
    python build_index.py                 # classical + deep
    python build_index.py --backend classical
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image

from pixsearch_zarar.dataset import load_dataset, summarise
from pixsearch_zarar.features import ClassicalExtractor
from pixsearch_zarar.index import VectorIndex

DEFAULT_DATA = r"D:\cvp\Corel-1K\Corel-1K"


def build_classical(records, out_dir: Path) -> Path:
    extractor = ClassicalExtractor()
    start = time.time()
    vectors = []
    for i, record in enumerate(records, 1):
        vectors.append(extractor.extract_path(record.path))
        if i % 200 == 0 or i == len(records):
            print(f"  classical {i}/{len(records)} images", flush=True)
    index = VectorIndex(np.stack(vectors), [r.path for r in records],
                        [r.label for r in records],
                        [r.label_name for r in records], "classical")
    path = out_dir / "classical.npz"
    index.save(path)
    print(f"Classical index: {index.size} vectors x {index.dim} dims "
          f"in {time.time() - start:.1f}s -> {path}")
    return path


def build_deep(records, out_dir: Path, batch_size: int = 32) -> Path:
    from pixsearch_zarar.deep import DeepExtractor

    extractor = DeepExtractor()
    print(f"Deep backend: EfficientNet-B0 on {extractor.device}")
    start = time.time()
    vectors = []
    for start_i in range(0, len(records), batch_size):
        batch_records = records[start_i:start_i + batch_size]
        images = []
        for record in batch_records:
            with Image.open(record.path) as image:
                images.append(image.convert("RGB"))
        vectors.append(extractor.extract_batch(images))
        done = min(start_i + batch_size, len(records))
        if done % 256 < batch_size or done == len(records):
            print(f"  deep {done}/{len(records)} images", flush=True)
    index = VectorIndex(np.concatenate(vectors), [r.path for r in records],
                        [r.label for r in records],
                        [r.label_name for r in records], extractor.name)
    path = out_dir / "deep.npz"
    index.save(path)
    print(f"Deep index: {index.size} vectors x {index.dim} dims "
          f"in {time.time() - start:.1f}s -> {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PixSearch indexes")
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--backend", choices=["both", "classical", "deep"],
                        default="both")
    parser.add_argument("--out", default="indexes")
    args = parser.parse_args()

    records = load_dataset(args.data)
    print(f"Dataset: {len(records)} images")
    for name, count in sorted(summarise(records).items()):
        print(f"  {name}: {count}")
    out_dir = Path(args.out)
    if args.backend in ("both", "classical"):
        build_classical(records, out_dir)
    if args.backend in ("both", "deep"):
        build_deep(records, out_dir)
    print("Done. Next: python evaluate.py")


if __name__ == "__main__":
    main()
