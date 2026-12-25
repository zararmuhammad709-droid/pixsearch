"""Prepare PixSearch for cloud deployment.

Author: Muhammad Zarar (BS Artificial Intelligence, COMSATS University Islamabad)

Creates small library thumbnails inside the project and rewrites both index
files so their image paths are relative (library/<class>/<file>.jpg). After
this, the app runs anywhere - laptop or Streamlit Community Cloud - without
the original dataset folder.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
LIBRARY = ROOT / "library"
THUMB_SIZE = (256, 256)


def main() -> None:
    total_bytes = 0
    count = 0
    for name in ("classical", "deep"):
        index_file = ROOT / "indexes" / f"{name}.npz"
        data = np.load(index_file, allow_pickle=False)
        vectors = data["vectors"]
        paths = [str(p) for p in data["paths"]]
        labels = data["labels"]
        label_names = [str(n) for n in data["label_names"]]

        new_paths = []
        for path, label_name in zip(paths, label_names):
            relative = Path("library") / label_name / Path(path).name
            new_paths.append(relative.as_posix())
            target = ROOT / relative
            if name == "classical" and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(path) as image:
                    thumb = image.convert("RGB")
                    thumb.thumbnail(THUMB_SIZE)
                    thumb.save(target, "JPEG", quality=82)
                total_bytes += target.stat().st_size
                count += 1

        np.savez_compressed(
            index_file,
            vectors=vectors,
            paths=np.array(new_paths),
            labels=labels,
            label_names=np.array(label_names),
            backend=data["backend"],
        )
        print(f"{name}: {len(new_paths)} relative paths written")

    print(f"thumbnails: {count} new, {total_bytes / 1e6:.1f} MB")
    all_thumbs = list(LIBRARY.rglob("*.jpg"))
    print(f"library total: {len(all_thumbs)} images, "
          f"{sum(p.stat().st_size for p in all_thumbs) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
