"""Wafer map defect classifier: interactive demo.

Run locally from the repo root:
    streamlit run app/streamlit_app.py

Needs two files in the repo:
    models/cnn_best.pt        (made by notebook 03)
    app/demo_samples.npz      (made by notebook 04)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402
import torch  # noqa: E402

from src.config import CLASSES  # noqa: E402
from src.data import resize_nearest  # noqa: E402
from src.gradcam import GradCAM  # noqa: E402
from src.root_causes import ROOT_CAUSES  # noqa: E402
from src.train import load_model  # noqa: E402
from src.viz import plot_gradcam, plot_wafer  # noqa: E402

MODEL_PATH = ROOT / "models" / "cnn_best.pt"
SAMPLES_PATH = ROOT / "app" / "demo_samples.npz"

st.set_page_config(page_title="Wafer Map Defect Classifier", layout="wide")
st.title("Wafer map defect classifier")
st.caption("CNN trained on WM-811K · Grad-CAM shows where the model looked · "
           "pattern → likely process root causes")


@st.cache_resource
def get_model_and_cam():
    model = load_model(MODEL_PATH, torch.device("cpu"))
    return model, GradCAM(model)


@st.cache_data
def get_samples():
    d = np.load(SAMPLES_PATH)
    return d["X"], d["y"]


if not MODEL_PATH.exists():
    st.error(f"Model file not found at {MODEL_PATH}. Train it with notebook 03 and add it to the repo.")
    st.stop()
model, cam = get_model_and_cam()

# ---------------------------------------------------------------- input
st.sidebar.header("Pick a wafer")
source = st.sidebar.radio("Source", ["Demo wafer from the test set", "Upload my own (.npy or .csv)"])
wafer, true_label = None, None

if source.startswith("Demo"):
    if not SAMPLES_PATH.exists():
        st.sidebar.warning("demo_samples.npz not found. Make it with notebook 04.")
    else:
        X, y = get_samples()
        available = [c for c in CLASSES if (y == CLASSES.index(c)).any()]
        cls = st.sidebar.selectbox("True pattern", available)
        idx = np.flatnonzero(y == CLASSES.index(cls))
        k = st.sidebar.slider("Example #", 1, len(idx), 1)
        wafer, true_label = X[idx[k - 1]], cls
else:
    st.sidebar.markdown("A 2D grid of **0** (no die), **1** (good), **2** (fail). Any size; "
                        "it's resized to 64×64.")
    up = st.sidebar.file_uploader("Wafer map file", type=["npy", "csv"])
    if up is not None:
        try:
            arr = np.load(up) if up.name.endswith(".npy") else np.loadtxt(up, delimiter=",")
            arr = np.asarray(arr)
            if arr.ndim != 2 or not set(np.unique(arr)).issubset({0, 1, 2}):
                st.sidebar.error("File must be a 2D grid containing only 0, 1 and 2.")
            else:
                wafer = resize_nearest(arr.astype(np.uint8), 64)
        except Exception as e:  # noqa: BLE001
            st.sidebar.error(f"Could not read file: {e}")

if wafer is None:
    st.info("Choose a wafer in the sidebar to get started.")
    st.stop()

# ---------------------------------------------------------------- predict
heat, probs, pred = cam(wafer)
pred_name = CLASSES[pred]

c1, c2, c3 = st.columns([1, 1, 1.2])
with c1:
    st.subheader("Wafer map")
    fig, ax = plt.subplots(figsize=(4, 4))
    plot_wafer(wafer, ax, f"true: {true_label}" if true_label else None)
    st.pyplot(fig)
    st.caption("Red = failed die")
with c2:
    st.subheader("Where the model looked")
    fig, ax = plt.subplots(figsize=(4, 4))
    plot_gradcam(wafer, heat, ax)
    st.pyplot(fig)
    st.caption("Grad-CAM: red/yellow = high attention")
with c3:
    st.subheader(f"Prediction: {pred_name}")
    st.metric("Confidence", f"{probs[pred]:.0%}")
    order = np.argsort(probs)
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.barh(np.array(CLASSES)[order], probs[order],
            color=["#c0392b" if i == pred else "#9aa5b1" for i in order])
    ax.set_xlim(0, 1)
    ax.set_xlabel("probability")
    fig.tight_layout()
    st.pyplot(fig)

# ---------------------------------------------------------------- root cause
rc = ROOT_CAUSES[pred_name]
st.divider()
st.subheader(f"What a process engineer would look at: {pred_name}")
st.markdown(f"**Looks like:** {rc['looks_like']}")
st.markdown(f"**Why it happens:** {rc['physics']}")
if rc["check"]:
    st.markdown("**Check first:**\n" + "\n".join(f"- {c}" for c in rc["check"]))
st.caption("Pattern-to-cause links are common associations that narrow the search; "
           "tool history and inline metrology confirm the actual cause.")
