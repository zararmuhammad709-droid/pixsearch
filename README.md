# 🔎 PixSearch — A Visual Search Engine

> **Upload an image. Find what looks like it.**

### 🚀 [Live demo — pixsearch-zarar.streamlit.app](https://pixsearch-zarar.streamlit.app)

Try it in the browser: upload any photo, or tap a sample, and compare
deep against classical search side by side.

[![Deep Precision@1](https://img.shields.io/badge/Deep_P%401-97.7%25-0ea5e9?style=for-the-badge)](results/results.csv)
[![Deep mAP](https://img.shields.io/badge/Deep_mAP-0.904-1d4ed8?style=for-the-badge)](results/results.csv)
[![Classical mAP](https://img.shields.io/badge/Classical_mAP-0.499-64748b?style=for-the-badge)](results/results.csv)
[![Dataset](https://img.shields.io/badge/Corel--1K-1%2C000_images-0369a1?style=for-the-badge)](#honest-evaluation)

**Author:** Muhammad Zarar · BS Artificial Intelligence, COMSATS University Islamabad  
**GitHub:** [zararmuhammad709-droid](https://github.com/zararmuhammad709-droid) · **LinkedIn:** [muhammad-zarar-ai](https://www.linkedin.com/in/muhammad-zarar-ai)

PixSearch is a content-based image retrieval (CBIR) system built from
scratch. It compares the two eras of computer vision on exactly the same
task and the same honest evaluation:

- 🎨 **Classical features** — colour, shape and texture described by hand
- 🧠 **Deep embeddings** — EfficientNet-B0, pretrained on ImageNet

Both are searched by cosine similarity over Corel-1K (1,000 images,
10 classes: africans, beaches, buildings, buses, dinosaurs, elephants,
flowers, food, horses, mountains).

![Classical vs deep retrieval quality](results/comparison.png?v=2)

## Headline results

Leave-one-out evaluation over all 1,000 images, query excluded from its
own ranking (see [Honest evaluation](#honest-evaluation)):

| Method | P@1 | P@5 | P@10 | P@20 | mAP |
|---|---|---|---|---|---|
| Classical (colour + shape + texture) | 0.812 | 0.752 | 0.714 | 0.665 | 0.499 |
| **Deep (EfficientNet-B0)** | **0.977** | **0.973** | **0.970** | **0.964** | **0.904** |

Deep features beat classical features by about **0.41 mAP**: pretrained
representations capture *what* is in the image, while colour, shape and
texture only describe how it looks. That gap, measured cleanly, is the
point of this project.

## How it works

```mermaid
flowchart LR
    A[Query image] --> B{Search method}
    B -->|Classical| C[Spatial HSV colour<br/>+ gradient shape<br/>+ LBP texture<br/>1,288 dims]
    B -->|Deep| D[EfficientNet-B0<br/>ImageNet pretrained<br/>1,280 dims]
    C --> E[L2-normalise]
    D --> E
    E --> F[Cosine similarity<br/>against 1,000-image index]
    F --> G[Ranked results<br/>with similarity scores]
```

| Method | How an image becomes numbers | Size |
|---|---|---|
| **Classical** | Spatial HSV colour histogram (global + 2×2 grid + centre) + gradient-orientation shape histogram + LBP texture, weighted 0.45 / 0.35 / 0.20 | 1,288 |
| **Deep** | EfficientNet-B0 pretrained on ImageNet, classification head removed, pooled feature | 1,280 |

Every vector is L2-normalised, so cosine similarity is a dot product and
search over 1,000 images takes well under a millisecond. The index is a
single NumPy `.npz` file — no FAISS install needed, which keeps setup
painless at this scale.

## Honest evaluation

Results use a **leave-one-out protocol**: every image takes a turn as the
query, and the query image itself is removed from its own ranking before
scoring. Leaving it in would fake a perfect Precision@1, because an image
is always most similar to itself — and it would quietly inflate Average
Precision too. Relevant = same class as the query. Metrics are
Precision@K, Recall@K and mean Average Precision (mAP), overall and per
class, with unit tests covering the metric code.

Reproduce everything:

```bash
python evaluate.py
# writes results/results.json, results/results.csv, results/comparison.png
```

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py             # web UI (indexes + library included)
python search_cli.py photo.jpg   # command-line search
python tests/test_metrics.py     # unit tests
```

On Windows you can also double-click `RUN_PIXSEARCH.bat`. To rebuild the
indexes from a dataset folder (one sub-folder per class, or flat numbered
images):

```bash
python build_index.py --data <dataset-folder>
python evaluate.py
python make_deploy_assets.py     # thumbnails + relative paths for cloud
```

## Project structure

```
pixsearch/
├── app.py                  # Streamlit UI (blue computer-vision theme)
├── build_index.py          # build classical + deep indexes
├── evaluate.py             # leave-one-out metrics + chart
├── search_cli.py           # command-line search
├── make_deploy_assets.py   # library thumbnails + relative index paths
├── pixsearch_zarar/
│   ├── dataset.py          # Corel-1K loader (class folders or flat)
│   ├── features.py         # classical colour + shape + texture
│   ├── deep.py             # EfficientNet-B0 embeddings
│   ├── index.py            # cosine index (.npz)
│   └── metrics.py          # P@K, R@K, mAP (query excluded)
├── tests/test_metrics.py   # metric unit tests
├── indexes/                # prebuilt .npz indexes (classical + deep)
├── library/                # 1,000 result thumbnails, by class
└── results/                # metrics JSON/CSV + comparison chart
```

## Design choices worth asking me about

- **Why a spatial colour grid?** A global histogram cannot tell
  sky-above-sand from sand-above-sky. The 2×2 grid plus centre crop can.
- **Why EfficientNet-B0?** It is the same backbone family I used in
  [RetinaScan AI](https://github.com/zararmuhammad709-droid/retinascan-ai),
  my diabetic-retinopathy screening system, so I know its behaviour well;
  it is also light enough to run on a laptop CPU and on free cloud tiers.
- **Why no FAISS?** At 1,000 images an exact NumPy dot product is already
  sub-millisecond. FAISS earns its keep at 100k+ images.
- **Why exclude the query?** Otherwise the headline metric measures
  self-similarity, not search quality.
- **What are the limits?** This searches a closed 1,000-image library, so
  an unseen kind of image returns its nearest neighbours, not a true match
  — the similarity score says how confident that match is. The deep model
  is pretrained, not fine-tuned on Corel-1K.

## Next steps

- Text-to-image search with CLIP ("red flower" → matching photos)
- A larger, modern corpus and approximate search (FAISS) at 100k+ scale
- Fine-tuning the embedding with a triplet/contrastive loss on the target
  domain

---

Built by **Muhammad Zarar** · BS Artificial Intelligence, COMSATS
University Islamabad. Part of a computer-vision portfolio that also
includes [RetinaScan AI](https://github.com/zararmuhammad709-droid/retinascan-ai)
(diabetic-retinopathy screening, APTOS 2019) and visual-tracking research
on long-term occlusion recovery.
