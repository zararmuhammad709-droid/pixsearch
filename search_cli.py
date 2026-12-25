"""Search from the command line.

Author: Muhammad Zarar

Usage:
    python search_cli.py path\\to\\image.jpg
    python search_cli.py path\\to\\image.jpg --backend classical --top-k 5
"""
from __future__ import annotations

import argparse
from pathlib import Path

from pixsearch_zarar.index import VectorIndex


def main() -> None:
    parser = argparse.ArgumentParser(description="PixSearch command-line search")
    parser.add_argument("image")
    parser.add_argument("--backend", choices=["deep", "classical"], default="deep")
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    index = VectorIndex.load(Path("indexes") / f"{args.backend}.npz")
    if args.backend == "deep":
        from pixsearch_zarar.deep import DeepExtractor
        query = DeepExtractor().extract_path(args.image)
    else:
        from pixsearch_zarar.features import ClassicalExtractor
        query = ClassicalExtractor().extract_path(args.image)

    print(f"Query: {args.image}  (method: {args.backend})")
    for hit in index.search(query, top_k=args.top_k):
        print(f"{hit.rank:2d}. {hit.label_name:12s} score={hit.score:.4f}  {hit.path}")


if __name__ == "__main__":
    main()
