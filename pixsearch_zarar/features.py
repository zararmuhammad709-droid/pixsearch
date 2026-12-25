"""Classical computer-vision features, written from scratch.

Author: Muhammad Zarar

Three complementary descriptors are fused with fixed weights:

1. Spatial colour histogram (HSV) - the image is split into a 2x2 grid plus
   a centre crop, so *where* a colour appears matters, not only how much of
   it there is. A single global histogram cannot tell sky-above-sand from
   sand-above-sky; the grid can.
2. Gradient orientation histogram - edge direction counted in a 4x4 grid of
   cells (the idea behind HOG, implemented here with plain NumPy/OpenCV so
   the project needs no scikit-image install).
3. Local Binary Pattern (LBP) histogram - texture: fur, leaves, brickwork.

Each part is L2-normalised, scaled by its weight, concatenated and
normalised again, so cosine similarity is a plain dot product.
"""
from __future__ import annotations

import cv2
import numpy as np


def l2_normalise(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(vector))
    if norm < 1e-10:
        return vector
    return vector / norm


def _hsv_histogram(bgr: np.ndarray, bins=(8, 6, 4)) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(bins),
                        [0, 180, 0, 256, 0, 256])
    return l2_normalise(hist)


def spatial_colour(bgr: np.ndarray) -> np.ndarray:
    """Global + 2x2 grid + centre HSV histograms."""
    height, width = bgr.shape[:2]
    parts = [_hsv_histogram(bgr)]
    for row in range(2):
        for col in range(2):
            patch = bgr[row * height // 2:(row + 1) * height // 2,
                        col * width // 2:(col + 1) * width // 2]
            parts.append(_hsv_histogram(patch, bins=(6, 4, 3)))
    centre = bgr[height // 4:3 * height // 4, width // 4:3 * width // 4]
    parts.append(_hsv_histogram(centre, bins=(6, 4, 3)))
    return l2_normalise(np.concatenate(parts))


def gradient_orientation(bgr: np.ndarray, cells=4, orientations=9) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (128, 128)).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx * gx + gy * gy)
    angle = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
    bin_index = np.minimum((angle / (180.0 / orientations)).astype(np.int32),
                           orientations - 1)
    cell = 128 // cells
    features = []
    for row in range(cells):
        for col in range(cells):
            mag = magnitude[row * cell:(row + 1) * cell,
                            col * cell:(col + 1) * cell].ravel()
            idx = bin_index[row * cell:(row + 1) * cell,
                            col * cell:(col + 1) * cell].ravel()
            hist = np.bincount(idx, weights=mag, minlength=orientations)
            features.append(l2_normalise(hist.astype(np.float32)))
    return l2_normalise(np.concatenate(features))


def lbp_texture(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (128, 128))
    centre = gray[1:-1, 1:-1]
    codes = np.zeros(centre.shape, dtype=np.uint8)
    neighbours = [(-1, -1), (-1, 0), (-1, 1), (0, 1),
                  (1, 1), (1, 0), (1, -1), (0, -1)]
    for bit, (dy, dx) in enumerate(neighbours):
        shifted = gray[1 + dy:gray.shape[0] - 1 + dy,
                       1 + dx:gray.shape[1] - 1 + dx]
        codes |= ((shifted >= centre).astype(np.uint8) << bit)
    # 4x4 grid of 59-bin uniform-pattern histograms would be large; a global
    # 256-bin histogram plus a centre histogram keeps texture and layout.
    global_hist = np.bincount(codes.ravel(), minlength=256).astype(np.float32)
    h, w = codes.shape
    centre_hist = np.bincount(codes[h // 4:3 * h // 4, w // 4:3 * w // 4].ravel(),
                              minlength=256).astype(np.float32)
    return l2_normalise(np.concatenate([l2_normalise(global_hist),
                                        l2_normalise(centre_hist)]))


class ClassicalExtractor:
    """Weighted fusion: colour 0.45, shape 0.35, texture 0.20."""

    name = "classical"
    weights = {"colour": 0.45, "shape": 0.35, "texture": 0.20}

    @property
    def dim(self) -> int:
        probe = np.zeros((64, 64, 3), dtype=np.uint8)
        return int(self.extract_bgr(probe).shape[0])

    def extract_bgr(self, bgr: np.ndarray) -> np.ndarray:
        if bgr is None or bgr.size == 0:
            raise ValueError("Empty image")
        if len(bgr.shape) == 2:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
        fused = np.concatenate([
            spatial_colour(bgr) * self.weights["colour"],
            gradient_orientation(bgr) * self.weights["shape"],
            lbp_texture(bgr) * self.weights["texture"],
        ])
        return l2_normalise(fused)

    def extract_path(self, path: str) -> np.ndarray:
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read image: {path}")
        return self.extract_bgr(image)
