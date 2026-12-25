# PixSearch — A Visual Search Engine

> Upload an image. Find what looks like it.

**Author:** Muhammad Zarar · BS Artificial Intelligence, COMSATS University Islamabad
**GitHub:** https://github.com/zararmuhammad709-droid · **LinkedIn:** https://www.linkedin.com/in/muhammad-zarar-ai

PixSearch is a content-based image retrieval (CBIR) system built from
scratch. It compares the two eras of computer vision on the same task:

hand-crafted classical features versus deep learning embeddings, searched
by cosine similarity over the Corel-1K dataset (1,000 images, 10 classes:
africans, beaches, buildings, buses, dinosaurs, elephants, flowers, food,
horses, mountains).

## The two search methods

| Method | How an image becomes numbers | Size |
|---|---|---|
| **Classical** | Spatial HSV colour histogram (global + 2x2 grid + centre) + gradient-orientation shape histogram + LBP texture, weighted 0.45 / 0.35 / 0.20 | 1,288 |
| **Deep** | EfficientNet-B0 pretrained on ImageNet, classification head removed, pooled feature | 1,280 |

Every vector is L2-normalised, so cosine similarity is a dot product and
search over 1,000 images takes well under a millisecond. The index is a
single NumPy `.npz` file — no FAISS install needed, which keeps setup on
Windows painless at this scale.

## Honest evaluation

Results use a **leave-one-out protocol**: every image takes a turn as the
query, and the query image itself is removed from its own ranking before
scoring. (Leaving it in would fake a perfect Precision@1, since an image
is always most similar to itself.) Relevant = same class as the query.
Metrics: Precision@K, Recall@K and mean Average Precision (mAP), overall
and per class. Run `python evaluate.py` to reproduce;
`results/results.json`, `results/results.csv` and `results/comparison.png`
are written automatically.

Measured on Corel-1K (1,000 queries, leave-one-out):

| Method | P@1 | P@5 | P@10 | P@20 | mAP |
|---|---|---|---|---|---|
| Classical | 0.812 | 0.752 | 0.714 | 0.665 | 0.499 |
| **Deep (EfficientNet-B0)** | **0.977** | **0.973** | **0.970** | **0.964** | **0.904** |

Deep features beat classical features by about 0.41 mAP: pretrained
representations understand *what* is in the image, while colour, shape and
texture only describe how it looks.

## Run it

```bat
BUILD_AND_EVALUATE.bat   :: build both indexes, then evaluate
RUN_PIXSEARCH.bat        :: open the Streamlit app in your browser
```

Or manually:

```bash
pip install -r requirements.txt
python build_index.py            # classical + deep indexes
python evaluate.py               # metrics + chart
streamlit run app.py             # web UI
python search_cli.py photo.jpg   # command-line search
python tests/test_metrics.py     # unit tests
```

The dataset path defaults to `D:\cvp\Corel-1K\Corel-1K` on the author's
machine; pass `--data <folder>` to `build_index.py` for any other location
(one sub-folder per class, or flat numbered images).

## Project structure

```
ZararPixSearch/
├── app.py                  # Streamlit UI
├── build_index.py          # build classical + deep indexes
├── evaluate.py             # leave-one-out metrics + chart
├── search_cli.py           # command-line search
├── pixsearch_zarar/
│   ├── dataset.py          # Corel-1K loader (class folders or flat)
│   ├── features.py         # classical colour + shape + texture
│   ├── deep.py             # EfficientNet-B0 embeddings
│   ├── index.py            # cosine index (.npz)
│   └── metrics.py          # P@K, R@K, mAP (query excluded)
├── tests/test_metrics.py
├── indexes/                # generated .npz indexes
└── results/                # generated metrics + chart
```

## Design choices worth asking me about

- **Why a spatial colour grid?** A global histogram cannot tell
  sky-above-sand from sand-above-sky. The 2x2 grid plus centre crop can.
- **Why EfficientNet-B0?** It is the same backbone family I used in
  RetinaScan, my diabetic-retinopathy screening system, so I know its
  behaviour well; it is also light enough to run on a laptop CPU.
- **Why no FAISS?** At 1,000 images an exact NumPy dot product is already
  sub-millisecond. FAISS earns its keep at 100k+ images.
- **Why exclude the query?** Otherwise the headline metric measures
  self-similarity, not search quality.

---

Built by **Muhammad Zarar**.
