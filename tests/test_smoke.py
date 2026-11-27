"""Quick check that the whole pipeline runs, using fake wafers.

Run from the repo root:  pytest -q
"""
import numpy as np
import pytest

from src.config import CLASSES
from src.data import build_and_save, load_processed, load_raw, resize_nearest
from src.synthetic import make_fake_lswmd


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("d")
    df = make_fake_lswmd(n_per_class=30, n_unlabeled=20)
    pkl = tmp / "fake.pkl"
    df.to_pickle(pkl)
    out = build_and_save(pkl, tmp, raw_df=load_raw(pkl))
    return load_processed(out)


def test_resize_keeps_values():
    m = np.random.default_rng(0).integers(0, 3, (37, 23)).astype(np.uint8)
    r = resize_nearest(m, 64)
    assert r.shape == (64, 64) and set(np.unique(r)) <= {0, 1, 2}


def test_split_is_disjoint_and_complete(data):
    parts = [set(data[k]) for k in ("train_idx", "val_idx", "test_idx")]
    assert sum(len(p) for p in parts) == len(data["y"])
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
    lots = data["lots"]
    assert not set(lots[data["train_idx"]]) & set(lots[data["test_idx"]])


def test_baseline_learns(data):
    from src.baseline import train_baseline
    from src.evaluate import report
    from src.features import extract_all
    F = extract_all(data["X"], n_jobs=1)
    rf = train_baseline(F, data["y"], data["train_idx"], max_none=None, n_estimators=50)
    r = report(data["y"][data["test_idx"]], rf.predict(F[data["test_idx"]]))
    assert r["macro_f1"] > 0.6


def test_cnn_forward_and_gradcam(data):
    torch = pytest.importorskip("torch")
    from src.gradcam import GradCAM
    from src.model import WaferCNN
    model = WaferCNN()
    out = model(torch.from_numpy(data["X"][:4]))
    assert out.shape == (4, len(CLASSES))
    heat, probs, c = GradCAM(model)(data["X"][0])
    assert heat.shape == (64, 64) and abs(probs.sum() - 1) < 1e-4
