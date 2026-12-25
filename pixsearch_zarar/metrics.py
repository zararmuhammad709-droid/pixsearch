"""Retrieval metrics with an honest leave-one-out protocol.

Author: Muhammad Zarar

Every image takes a turn as the query, and the query image itself is
removed from its own result list before scoring. Leaving it in would make
Precision@1 a meaningless 100%, because an image is always most similar
to itself. Relevant = same class as the query.
"""
from __future__ import annotations

import numpy as np


def precision_at_k(retrieved_labels, query_label, k):
    top = np.asarray(retrieved_labels)[:k]
    return float((top == query_label).sum() / k) if k > 0 else 0.0


def recall_at_k(retrieved_labels, query_label, k, total_relevant):
    if total_relevant <= 0:
        return 0.0
    top = np.asarray(retrieved_labels)[:k]
    return float((top == query_label).sum() / total_relevant)


def average_precision(retrieved_labels, query_label, total_relevant):
    retrieved = np.asarray(retrieved_labels)
    hits = (retrieved == query_label).astype(np.float64)
    if hits.sum() == 0 or total_relevant <= 0:
        return 0.0
    precisions = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((precisions * hits).sum() / total_relevant)


def evaluate_index(index, k_values=(1, 5, 10, 20)):
    """Leave-one-out evaluation over the whole indexed corpus."""
    similarity = index.similarity_matrix()
    np.fill_diagonal(similarity, -np.inf)  # remove the query itself
    order = np.argsort(-similarity, axis=1)
    # The query itself sorts last (score -inf); drop it completely so it
    # cannot count as a relevant hit in Average Precision.
    retrieved_labels = index.labels[order][:, :-1]

    totals = {label: int((index.labels == label).sum()) - 1
              for label in np.unique(index.labels)}
    per_query_ap = []
    rows = {f"P@{k}": [] for k in k_values}
    rows.update({f"R@{k}": [] for k in k_values})
    per_class_ap: dict[str, list[float]] = {}

    for i in range(index.size):
        label = int(index.labels[i])
        total_relevant = totals[label]
        ap = average_precision(retrieved_labels[i], label, total_relevant)
        per_query_ap.append(ap)
        per_class_ap.setdefault(index.label_names[i], []).append(ap)
        for k in k_values:
            rows[f"P@{k}"].append(precision_at_k(retrieved_labels[i], label, k))
            rows[f"R@{k}"].append(
                recall_at_k(retrieved_labels[i], label, k, total_relevant))

    metrics = {name: float(np.mean(values)) for name, values in rows.items()}
    metrics["mAP"] = float(np.mean(per_query_ap))
    metrics["queries"] = index.size
    metrics["per_class_mAP"] = {
        name: float(np.mean(values)) for name, values in sorted(per_class_ap.items())
    }
    return metrics
