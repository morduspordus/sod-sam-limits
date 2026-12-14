"""Checks of the Dec 14 color-model test: sodsam/colormodel.py and fusion2's +color / +colagree / sod."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sodsam import colormodel, data, pipeline
from sodsam.fusion2 import fuse2, prepare

PAPER = {"a": 47.97, "b": 53.76, "d": 182.6, "sigma": 42.73, "lam": 40.33, "c_neg": -13.08}


def synthetic(seed=0):
    rng = np.random.default_rng(seed)
    H, W = 60, 80
    img = np.zeros((H, W, 3), np.uint8)
    img[...] = (30, 60, 200)                                   # blue background
    obj = np.zeros((H, W), bool)
    obj[15:45, 20:60] = True
    img[obj] = (210, 40, 30)                                    # red object
    img = np.clip(img.astype(int) + rng.integers(-15, 16, img.shape), 0, 255).astype(np.uint8)
    sod = np.where(obj, 220, 20).astype(np.uint8)
    sod[15:45, 50:60] = 60                                      # SOD misses the right part of the object
    sam = [obj.astype(np.uint8)] * 3
    return {"img": img, "sod": sod, "sam": sam, "gt": obj}, obj


def test_llr_sign():
    inp, obj = synthetic()
    llr = colormodel.color_llr(inp["img"], obj, ~obj)
    assert (llr[obj] > 0).mean() > 0.99 and (llr[~obj] < 0).mean() > 0.99


def test_llr_degenerate():
    inp, obj = synthetic()
    z = np.zeros(obj.shape, bool)
    assert not colormodel.color_llr(inp["img"], z, ~z).any()


def test_loglik_matches_sklearn():
    sk = pytest.importorskip("sklearn.mixture")
    rng = np.random.default_rng(1)
    X = np.concatenate([rng.normal(0.2, 0.05, (3000, 3)), rng.normal(0.7, 0.1, (2000, 3))])
    g = colormodel.fit_gmm(X, k=2)
    m = sk.GaussianMixture(2, covariance_type="full", reg_covar=colormodel.REG)
    m.weights_, m.means_, m.covariances_ = g
    m.precisions_cholesky_ = np.linalg.cholesky(np.linalg.inv(g[2]))
    assert np.allclose(colormodel.loglik(g, X), m.score_samples(X), atol=1e-8)
    # the fit is as good as scikit-learn's own (mean log-likelihood within 0.02)
    ref = sk.GaussianMixture(2, covariance_type="full", reg_covar=colormodel.REG, random_state=0).fit(X)
    assert colormodel.loglik(g, X).mean() > ref.score(X) - 0.02


@pytest.mark.parametrize("mod", ["color", "colagree"])
def test_zero_weight_is_base(mod):
    inp, _ = synthetic()
    x = prepare(inp)
    base = fuse2(x, "linear", "paper", "binary", PAPER)
    assert np.array_equal(base, fuse2(prepare(inp), f"linear+{mod}", "paper", "binary", {**PAPER, "g_c": 0.0}))


def test_color_extends_to_same_color():
    inp, obj = synthetic()
    x = prepare(inp)
    th = {"a": 10.0, "d": 0.0, "sigma": 10.0, "lam": 0.0, "g_c": 20.0}
    out = fuse2(x, "sod+color", "potts", "binary", th) > 0
    base = fuse2(x, "sod", "potts", "binary", th) > 0
    # the missed red part is recovered by the color term, not by the SOD map alone
    assert not base[15:45, 52:58].any() and out[15:45, 52:58].all()


def test_sod_unary_ignores_sam():
    inp, _ = synthetic()
    th = {"a": 20.0, "d": 5.0, "sigma": 20.0, "lam": 5.0, "g_c": 3.0}
    a = fuse2(prepare(inp), "sod+color", "potts", "binary", th)
    inp2 = dict(inp, sam=[np.zeros_like(inp["sam"][0])] * 3)
    assert np.array_equal(a, fuse2(prepare(inp2), "sod+color", "potts", "binary", th))


def test_real_image_zero_weight():
    ds = "MSOD"
    try:
        ids = data.list_ids(ds)[:3]
        scores = pipeline.load_scores("samba", ds, "mask_zoom")
    except Exception as e:                       # no local data
        pytest.skip(str(e))
    for i in ids:
        inp = pipeline.load_inputs("samba", ds, "mask_zoom", i, scores)
        base = fuse2(prepare(inp), "linear", "paper", "binary", PAPER)
        for mod in ("color", "colagree"):
            x = prepare(inp)
            assert np.array_equal(base, fuse2(x, f"linear+{mod}", "paper", "binary", {**PAPER, "g_c": 0.0}))
            llr = colormodel.color_llr(inp["img"], x["sod_mask"], ~x["sod_mask"])
            assert np.isfinite(llr).all() and llr.shape == x["sod_mask"].shape
