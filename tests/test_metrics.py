"""Tests for PixSearch metrics. Author: Muhammad Zarar.

Run: python -m pytest tests -q   (or python tests/test_metrics.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pixsearch_zarar.metrics import average_precision, precision_at_k, recall_at_k


def test_precision_at_k():
    assert precision_at_k([1, 1, 0, 1], 1, 2) == 1.0
    assert precision_at_k([1, 0, 0, 1], 1, 4) == 0.5


def test_recall_at_k():
    assert recall_at_k([1, 0, 1, 0], 1, 4, total_relevant=4) == 0.5


def test_average_precision_perfect():
    assert average_precision([1, 1, 1, 0], 1, total_relevant=3) == 1.0


if __name__ == "__main__":
    test_precision_at_k()
    test_recall_at_k()
    test_average_precision_perfect()
    print("All PixSearch metric tests passed.")
