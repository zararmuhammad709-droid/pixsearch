"""Cosine-similarity index stored as a single .npz file.

Author: Muhammad Zarar

For a 1,000-image corpus a NumPy matrix multiply is exact and takes well
under a millisecond, so this project deliberately avoids a FAISS install
(which is the step that breaks most often on Windows) without losing any
accuracy: every vector is L2-normalised, so dot product = cosine.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import l2_normalise


@dataclass
class SearchHit:
    rank: int
    score: float
    path: str
    label: int
    label_name: str


class VectorIndex:
    def __init__(self, vectors, paths, labels, label_names, backend):
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.paths = list(paths)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.label_names = list(label_names)
        self.backend = backend
        if self.vectors.shape[0] != len(self.paths):
            raise ValueError("Vectors and paths have different lengths")

    @property
    def size(self) -> int:
        return int(self.vectors.shape[0])

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])

    def search(self, query: np.ndarray, top_k: int = 10,
               exclude_index: int | None = None) -> list[SearchHit]:
        scores = self.vectors @ l2_normalise(query)
        if exclude_index is not None:
            scores = scores.copy()
            scores[exclude_index] = -np.inf
        order = np.argsort(-scores)[:top_k]
        return [
            SearchHit(rank=i + 1, score=float(scores[j]), path=self.paths[j],
                      label=int(self.labels[j]), label_name=self.label_names[j])
            for i, j in enumerate(order)
        ]

    def similarity_matrix(self) -> np.ndarray:
        return self.vectors @ self.vectors.T

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, vectors=self.vectors, paths=np.array(self.paths),
            labels=self.labels, label_names=np.array(self.label_names),
            backend=np.array(self.backend))

    @classmethod
    def load(cls, path: str | Path) -> "VectorIndex":
        data = np.load(path, allow_pickle=False)
        return cls(data["vectors"], data["paths"].tolist(), data["labels"],
                   data["label_names"].tolist(), str(data["backend"]))
