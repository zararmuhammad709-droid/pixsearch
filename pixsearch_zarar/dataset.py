"""Dataset loading for PixSearch.

Author: Muhammad Zarar (BS Artificial Intelligence, COMSATS University Islamabad)

The Corel-1K dataset on this machine is stored as one folder per class:
    Corel-1K/africans/*.jpg, Corel-1K/beaches/*.jpg, ...
This loader also accepts a flat folder of numbered images (0.jpg..999.jpg),
where the class is image_number // 100, which is the original Wang layout.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

COREL_CLASSES = [
    "africans", "beaches", "buildings", "buses", "dinosaurs",
    "elephants", "flowers", "food", "horses", "mountains",
]


@dataclass
class ImageRecord:
    path: str
    label: int
    label_name: str


def load_dataset(root: str | Path) -> list[ImageRecord]:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {root}")

    # Layout A: one sub-folder per class.
    class_dirs = sorted(d for d in root.iterdir() if d.is_dir())
    records: list[ImageRecord] = []
    if class_dirs:
        for label, folder in enumerate(class_dirs):
            for image in sorted(folder.iterdir()):
                if image.suffix.lower() in IMAGE_EXTENSIONS:
                    records.append(ImageRecord(str(image), label, folder.name))
        if records:
            return records

    # Layout B: flat numbered images, class = number // 100.
    for image in sorted(root.iterdir()):
        if image.suffix.lower() in IMAGE_EXTENSIONS and image.stem.isdigit():
            label = int(image.stem) // 100
            name = COREL_CLASSES[label] if label < len(COREL_CLASSES) else str(label)
            records.append(ImageRecord(str(image), label, name))
    if not records:
        raise ValueError(f"No images found under {root}")
    return records


def summarise(records: list[ImageRecord]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        counts[record.label_name] = counts.get(record.label_name, 0) + 1
    return counts
