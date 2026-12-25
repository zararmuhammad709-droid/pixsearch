"""PixSearch - visual search engine UI.

Author: Muhammad Zarar (BS Artificial Intelligence, COMSATS University Islamabad)

A computer-vision demo comparing classical features against deep
EfficientNet-B0 embeddings on Corel-1K, with honest leave-one-out metrics.

Run:  streamlit run app.py     (or double-click RUN_PIXSEARCH.bat)
"""
from __future__ import annotations

import io
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from pixsearch_zarar.features import ClassicalExtractor
from pixsearch_zarar.index import VectorIndex

st.set_page_config(page_title="PixSearch by Muhammad Zarar", page_icon="🔎",
                   layout="wide", initial_sidebar_state="expanded")

# ---------------------------------------------------------------------------
# Theme: deep blue, neural-network wires, glass cards
# ---------------------------------------------------------------------------
NETWORK_SVG = """
<svg class="net" viewBox="0 0 1200 340" preserveAspectRatio="xMidYMid slice"
     xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="wire" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#38bdf8" stop-opacity=".55"/>
      <stop offset="1" stop-color="#818cf8" stop-opacity=".15"/>
    </linearGradient>
  </defs>
  <g stroke="url(#wire)" stroke-width="1.4">
    <path d="M60 260 L220 120 L390 210 L560 70 L740 180 L920 60 L1120 170" fill="none"/>
    <path d="M60 260 L300 300 L560 70 L820 290 L1120 170" fill="none"/>
    <path d="M220 120 L470 300 L740 180 L1010 300" fill="none"/>
    <path d="M390 210 L650 300 L920 60" fill="none"/>
    <path d="M120 60 L390 210 L650 90 L920 60" fill="none"/>
    <path d="M120 60 L220 120 L300 300" fill="none"/>
  </g>
  <g fill="#7dd3fc">
    <circle cx="60" cy="260" r="5"/><circle cx="220" cy="120" r="7"/>
    <circle cx="390" cy="210" r="6"/><circle cx="560" cy="70" r="8"/>
    <circle cx="740" cy="180" r="6"/><circle cx="920" cy="60" r="7"/>
    <circle cx="1120" cy="170" r="6"/><circle cx="300" cy="300" r="5"/>
    <circle cx="470" cy="300" r="5"/><circle cx="650" cy="90" r="5"/>
    <circle cx="820" cy="290" r="6"/><circle cx="1010" cy="300" r="5"/>
    <circle cx="120" cy="60" r="5"/><circle cx="650" cy="300" r="5"/>
  </g>
  <g fill="none" stroke="#38bdf8" stroke-opacity=".5">
    <circle cx="560" cy="70" r="18"/><circle cx="220" cy="120" r="15"/>
    <circle cx="920" cy="60" r="15"/>
  </g>
</svg>
"""

st.markdown(f"""
<style>
  .stApp {{
    background:
      radial-gradient(900px 500px at 85% -10%, rgba(56,189,248,.22), transparent 60%),
      radial-gradient(800px 480px at -10% 20%, rgba(99,102,241,.20), transparent 60%),
      linear-gradient(160deg, #04101f 0%, #071a33 45%, #0a2450 100%);
    color: #e6f0ff;
  }}
  #MainMenu, footer, header {{ visibility: hidden; }}
  .block-container {{ padding-top: 1.2rem; max-width: 1280px; }}
  section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, rgba(6,24,48,.97), rgba(4,16,34,.97));
    border-right: 1px solid rgba(56,189,248,.25);
  }}
  .hero {{
    position: relative; overflow: hidden; border-radius: 22px;
    padding: 34px 38px 28px; margin-bottom: 18px;
    background: linear-gradient(120deg, rgba(2,32,71,.88), rgba(8,47,107,.72) 55%, rgba(14,116,233,.45));
    border: 1px solid rgba(125,211,252,.45);
    box-shadow: 0 18px 50px rgba(2,12,27,.55), inset 0 1px 0 rgba(255,255,255,.12);
  }}
  .hero .net {{ position: absolute; inset: 0; width: 100%; height: 100%; opacity: .8; }}
  .hero-inner {{ position: relative; z-index: 1; }}
  .eyebrow {{
    font-family: ui-monospace, monospace; letter-spacing: .28em; font-size: 12px;
    color: #7dd3fc; text-transform: uppercase; margin-bottom: 8px;
  }}
  .hero h1 {{
    font-size: 58px; line-height: 1.02; margin: 0 0 10px; font-weight: 850;
    background: linear-gradient(92deg, #ffffff 20%, #7dd3fc 60%, #a5b4fc);
    -webkit-background-clip: text; background-clip: text; color: transparent;
  }}
  .hero p {{ font-size: 18px; color: #cfe7ff; max-width: 760px; margin: 0 0 14px; }}
  .author-line {{ color: #93c5fd; font-size: 15px; }}
  .author-line b {{ color: #ffffff; }}
  .chip-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }}
  .chip {{
    border: 1px solid rgba(125,211,252,.5); color: #bae6fd; border-radius: 999px;
    padding: 5px 12px; font-size: 13px; background: rgba(2,32,71,.55);
    font-family: ui-monospace, monospace;
  }}
  .cards {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 6px 0 20px; }}
  .card {{
    border-radius: 18px; padding: 18px 18px 14px;
    background: linear-gradient(150deg, rgba(13,42,84,.85), rgba(7,26,51,.75));
    border: 1px solid rgba(96,165,250,.35);
    box-shadow: 0 10px 30px rgba(2,12,27,.45);
  }}
  .card .label {{ font-size: 12px; letter-spacing: .14em; text-transform: uppercase; color: #93c5fd; }}
  .card .value {{ font-size: 36px; font-weight: 820; color: #fff; line-height: 1.15; }}
  .card .value span {{ color: #38bdf8; }}
  .card .note {{ font-size: 13px; color: #b9d7f7; }}
  .section-title {{ font-size: 24px; font-weight: 780; color: #fff; margin: 18px 0 4px; }}
  .section-sub {{ color: #a9c8ec; margin-bottom: 12px; }}
  div[data-testid="stFileUploader"] section {{
    background: rgba(8,35,72,.65); border: 1.5px dashed rgba(56,189,248,.65);
    border-radius: 18px;
  }}
  div[data-testid="stImage"] img {{
    border-radius: 14px; border: 1px solid rgba(125,211,252,.35);
    box-shadow: 0 10px 26px rgba(2,12,27,.5);
  }}
  .hit-caption {{ font-size: 13px; color: #cfe7ff; margin: 6px 0 2px; }}
  .hit-caption b {{ color: #fff; text-transform: capitalize; }}
  .score-bar {{ height: 6px; border-radius: 999px; background: rgba(148,197,255,.18); margin-bottom: 14px; }}
  .score-fill {{ height: 6px; border-radius: 999px;
    background: linear-gradient(90deg, #0ea5e9, #38bdf8, #818cf8); }}
  .steps {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-top: 8px; }}
  .step {{ border-radius: 18px; padding: 18px;
    background: rgba(8,35,72,.55); border: 1px solid rgba(96,165,250,.30); }}
  .step .num {{ font-family: ui-monospace, monospace; color: #38bdf8; font-size: 13px; letter-spacing: .2em; }}
  .step h4 {{ color: #fff; margin: 6px 0; font-size: 18px; }}
  .step p {{ color: #b9d7f7; font-size: 14px; margin: 0; }}
  .footer {{ text-align: center; color: #8fb8e8; margin: 34px 0 8px; font-size: 14px; }}
  .footer b {{ color: #fff; }}
  .footer a {{ color: #7dd3fc; text-decoration: none; }}
  /* Every label, button and caption: bright text on dark blue, never white-on-white */
  .stApp p, .stApp li, .stApp label, .stApp span,
  div[data-testid="stMarkdownContainer"] p,
  div[data-testid="stMarkdownContainer"] li,
  div[data-testid="stCaptionContainer"], div[data-testid="stCaptionContainer"] p,
  div[data-testid="stWidgetLabel"] p, .stRadio label p,
  section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] li,
  section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] span,
  section[data-testid="stSidebar"] h3 {{ color: #eaf4ff !important; }}
  div[data-testid="stCaptionContainer"] p {{ color: #b9d7f7 !important; }}
  .stButton > button, div[data-testid="stFileUploader"] button {{
    background: linear-gradient(120deg, #075985, #0369a1 55%, #1d4ed8) !important;
    color: #ffffff !important; border: 1px solid rgba(125,211,252,.8) !important;
    border-radius: 12px !important; font-weight: 700 !important;
    box-shadow: 0 8px 22px rgba(2,12,27,.45);
  }}
  .stButton > button p, div[data-testid="stFileUploader"] button p {{
    color: #ffffff !important; }}
  .stButton > button:hover, div[data-testid="stFileUploader"] button:hover {{
    background: linear-gradient(120deg, #0284c7, #0ea5e9 55%, #2563eb) !important;
    color: #ffffff !important; border-color: #bae6fd !important;
  }}
  .stButton > button:active, .stButton > button:focus {{
    background: linear-gradient(120deg, #0ea5e9, #38bdf8) !important;
    color: #04263f !important;
  }}
  .stButton > button:active p, .stButton > button:focus p {{ color: #04263f !important; }}
  div[data-testid="stFileUploader"] section span,
  div[data-testid="stFileUploader"] section small,
  div[data-testid="stFileUploader"] section div {{ color: #dbeafe !important; }}
  div[data-testid="stFileUploader"] svg {{ fill: #7dd3fc !important; color: #7dd3fc !important; }}
  section[data-testid="stSidebar"] table {{ background: rgba(8,35,72,.65); border-radius: 10px; }}
  section[data-testid="stSidebar"] th, section[data-testid="stSidebar"] td {{
    color: #eaf4ff !important; border-color: rgba(96,165,250,.35) !important;
    background: transparent !important;
  }}
  section[data-testid="stSidebar"] a {{ color: #7dd3fc !important; }}
  div[data-testid="stSlider"] label p {{ color: #eaf4ff !important; }}
  @media (max-width: 900px) {{
    .cards {{ grid-template-columns: repeat(2, 1fr); }}
    .steps {{ grid-template-columns: 1fr; }}
    .hero h1 {{ font-size: 40px; }}
  }}
</style>
<div class="hero">
  {NETWORK_SVG}
  <div class="hero-inner">
    <div class="eyebrow">// Computer Vision · Content-Based Image Retrieval</div>
    <h1>PixSearch</h1>
    <p>Upload an image. Find what looks like it. A visual search engine that
       compares hand-crafted classical features against deep EfficientNet-B0
       embeddings — measured honestly on 1,000 images.</p>
    <div class="author-line">Built by <b>Muhammad Zarar</b> · BS Artificial Intelligence,
      COMSATS University Islamabad</div>
    <div class="chip-row">
      <span class="chip">EfficientNet-B0</span><span class="chip">PyTorch</span>
      <span class="chip">OpenCV</span><span class="chip">Cosine Similarity</span>
      <span class="chip">Corel-1K</span><span class="chip">Streamlit</span>
    </div>
  </div>
</div>
<div class="cards">
  <div class="card"><div class="label">Deep · Precision@1</div>
    <div class="value">97.7<span>%</span></div>
    <div class="note">First result is the right class</div></div>
  <div class="card"><div class="label">Deep · mAP</div>
    <div class="value">0.904</div>
    <div class="note">Mean average precision, leave-one-out</div></div>
  <div class="card"><div class="label">Classical · mAP</div>
    <div class="value">0.499</div>
    <div class="note">Colour + shape + texture baseline</div></div>
  <div class="card"><div class="label">Image library</div>
    <div class="value">1,000</div>
    <div class="note">Corel-1K · 10 classes · 100 each</div></div>
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def load_index(name: str) -> VectorIndex:
    return VectorIndex.load(Path("indexes") / f"{name}.npz")


@st.cache_resource
def classical_extractor() -> ClassicalExtractor:
    return ClassicalExtractor()


@st.cache_resource
def deep_extractor():
    from pixsearch_zarar.deep import DeepExtractor
    return DeepExtractor()


def sample_queries(index: VectorIndex) -> list[tuple[str, str]]:
    """One example image per chosen class, for one-click demos."""
    wanted = ["horses", "beaches", "flowers", "dinosaurs", "buses"]
    samples = []
    for name in wanted:
        for path, label_name in zip(index.paths, index.label_names):
            if label_name == name:
                samples.append((name, path))
                break
    return samples


def main() -> None:
    with st.sidebar:
        st.markdown("### ⚙️ Search settings")
        backend_label = st.radio(
            "Search method",
            ["🧠 Deep — EfficientNet-B0", "🎨 Classical — colour, shape, texture"])
        backend = "deep" if "Deep" in backend_label else "classical"
        top_k = st.slider("Results to show", 4, 20, 10, step=2)
        st.markdown("---")
        st.markdown("### 📊 Measured results")
        st.markdown(
            "Leave-one-out on Corel-1K, query excluded from its own ranking:\n\n"
            "| Method | P@1 | P@10 | mAP |\n|---|---|---|---|\n"
            "| Classical | 0.812 | 0.714 | 0.499 |\n"
            "| **Deep** | **0.977** | **0.970** | **0.904** |")
        st.markdown("---")
        st.markdown("### 👤 Author")
        st.markdown(
            "**Muhammad Zarar**  \nBS Artificial Intelligence  \n"
            "COMSATS University Islamabad  \n"
            "[GitHub](https://github.com/zararmuhammad709-droid) · "
            "[LinkedIn](https://www.linkedin.com/in/muhammad-zarar-ai)")

    index_path = Path("indexes") / f"{backend}.npz"
    if not index_path.exists():
        st.error("Index not built yet. Double-click BUILD_AND_EVALUATE.bat first.")
        return
    index = load_index(backend)

    st.markdown('<div class="section-title">🔍 Try the search</div>'
                '<div class="section-sub">Upload any photo — or tap a sample '
                'below — and PixSearch returns the most similar images from '
                'its library, ranked by cosine similarity.</div>',
                unsafe_allow_html=True)

    uploaded = st.file_uploader("Drop an image here",
                                type=["jpg", "jpeg", "png", "bmp", "webp"])

    samples = sample_queries(index)
    if samples:
        st.caption("No photo handy? Try a sample:")
        columns = st.columns(len(samples))
        for column, (name, path) in zip(columns, samples):
            with column:
                st.image(path, use_container_width=True)
                if st.button(name.capitalize(), key=f"sample-{name}",
                             use_container_width=True):
                    st.session_state["sample_path"] = path
                    st.session_state["sample_name"] = f"sample: {name}"

    image = None
    image_name = ""
    if uploaded is not None:
        image = Image.open(io.BytesIO(uploaded.read())).convert("RGB")
        image_name = uploaded.name
        st.session_state.pop("sample_path", None)
    elif st.session_state.get("sample_path"):
        image = Image.open(st.session_state["sample_path"]).convert("RGB")
        image_name = st.session_state.get("sample_name", "sample")

    if image is not None:
        start = time.time()
        if backend == "deep":
            query = deep_extractor().extract_pil(image)
        else:
            bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            query = classical_extractor().extract_bgr(bgr)
        hits = index.search(query, top_k=top_k)
        elapsed_ms = (time.time() - start) * 1000

        left, right = st.columns([1, 2.4])
        with left:
            st.markdown('<div class="section-title">Your image</div>',
                        unsafe_allow_html=True)
            st.image(image, use_container_width=True, caption=image_name)
            st.caption(f"Method: {backend_label} · {elapsed_ms:.0f} ms · "
                       f"library: {index.size} images")
        with right:
            st.markdown('<div class="section-title">Most similar</div>',
                        unsafe_allow_html=True)
            columns = st.columns(5)
            for i, hit in enumerate(hits):
                with columns[i % 5]:
                    st.image(hit.path, use_container_width=True)
                    percent = max(0.0, min(1.0, hit.score)) * 100
                    st.markdown(
                        f'<div class="hit-caption">#{hit.rank} '
                        f'<b>{hit.label_name}</b> · {hit.score:.3f}</div>'
                        f'<div class="score-bar"><div class="score-fill" '
                        f'style="width:{percent:.0f}%"></div></div>',
                        unsafe_allow_html=True)

    st.markdown("""
    <div class="section-title">🧭 How it works</div>
    <div class="steps">
      <div class="step"><div class="num">STEP 01</div>
        <h4>Image → numbers</h4>
        <p>Classical features describe colour, shape and texture by hand.
           EfficientNet-B0, pretrained on ImageNet, describes what the
           image <i>means</i> in 1,280 numbers.</p></div>
      <div class="step"><div class="num">STEP 02</div>
        <h4>Cosine search</h4>
        <p>Every library image is stored as a normalised vector. Similarity
           is a dot product, so searching 1,000 images takes well under a
           millisecond.</p></div>
      <div class="step"><div class="num">STEP 03</div>
        <h4>Honest measurement</h4>
        <p>Leave-one-out evaluation with the query removed from its own
           ranking: deep mAP 0.904 against classical 0.499. No inflated
           numbers.</p></div>
    </div>
    <div class="footer">PixSearch · built by <b>Muhammad Zarar</b> ·
      BS Artificial Intelligence, COMSATS University Islamabad ·
      <a href="https://github.com/zararmuhammad709-droid">GitHub</a> ·
      <a href="https://www.linkedin.com/in/muhammad-zarar-ai">LinkedIn</a></div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
