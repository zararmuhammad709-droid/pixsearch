"""Evaluate both PixSearch backends and write the results.

Author: Muhammad Zarar

Writes results/results.json, results/results.csv and
results/comparison.png. Protocol: leave-one-out, query image excluded
from its own ranking (see pixsearch_zarar/metrics.py).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from pixsearch_zarar.index import VectorIndex
from pixsearch_zarar.metrics import evaluate_index


def main() -> None:
    results = {}
    for name in ("classical", "deep"):
        path = Path("indexes") / f"{name}.npz"
        if not path.exists():
            print(f"Skipping {name}: {path} not found. Run build_index.py first.")
            continue
        index = VectorIndex.load(path)
        metrics = evaluate_index(index)
        results[name] = metrics
        print(f"\n{name} ({index.size} images, {index.dim} dims)")
        for key in ("P@1", "P@5", "P@10", "P@20", "R@10", "mAP"):
            print(f"  {key}: {metrics[key]:.4f}")
        print("  per-class mAP:")
        for class_name, value in metrics["per_class_mAP"].items():
            print(f"    {class_name}: {value:.4f}")

    if not results:
        return
    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["backend", "P@1", "P@5", "P@10", "P@20", "R@10", "mAP"])
        for name, metrics in results.items():
            writer.writerow([name] + [f"{metrics[k]:.4f}" for k in
                                      ("P@1", "P@5", "P@10", "P@20", "R@10", "mAP")])
    _chart(results, out / "comparison.png")
    print(f"\nSaved {out / 'results.json'}, {out / 'results.csv'} "
          f"and {out / 'comparison.png'}")


def _chart(results: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = ["P@1", "P@5", "P@10", "P@20", "mAP"]
    labels = {"classical": "Classical (colour+shape+texture)",
              "deep": "Deep (EfficientNet-B0)"}
    colours = {"classical": "#94a3b8", "deep": "#0284c7"}
    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=220)
    width = 0.38
    for i, (name, metrics) in enumerate(results.items()):
        values = [metrics[k] for k in keys]
        positions = [x + (i - (len(results) - 1) / 2) * width
                     for x in range(len(keys))]
        bars = ax.bar(positions, values, width=width,
                      label=labels.get(name, name), color=colours.get(name))
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.015,
                    f"{value:.3f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(keys)), keys)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    fig.suptitle("PixSearch by Muhammad Zarar", fontsize=17,
                 fontweight="bold", color="#0c4a6e", y=0.99)
    ax.set_title("Corel-1K leave-one-out retrieval  ·  1,000 images  ·  query excluded",
                 fontsize=11.5, color="#475569", pad=42)
    # Legend above the axes, clear of bars and value labels.
    ax.legend(frameon=False, fontsize=11.5, loc="lower center",
              bbox_to_anchor=(0.5, 1.02), ncol=2, handlelength=1.4)
    ax.yaxis.grid(True, color="#e2e8f0", linewidth=0.9, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
