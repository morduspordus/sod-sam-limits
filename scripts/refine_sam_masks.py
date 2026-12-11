"""Refine each of SAM's three masks with dense CRF or a graph cut before the fusion (Dec 10 question).

Input: output/<sod>/<ds>/sam_mask_zoom/{id}_{k}.png (k = 1..3, the mask = probability >= 128 exactly) and
{id}_{k}_p.png (SAM's probability, 0..255). Each mask is refined from its own probability p = prob/255:
  crf  dense CRF (sodsam.dense_crf, Kraehenbuehl & Koltun) with unary -log p; the refined probability is the CRF
       marginal and the refined mask is marginal >= 128.
  gc   binary graph cut, unary -log p / -log(1 - p), 4-connected Potts weights lam * exp(-|C_p - C_q|^2 / (2 sigma^2))
       on the RGB image, max-flow (PyMaxflow). The probability file is copied unchanged (the vote reads only the
       masks); with lam = 0 the cut is exactly prob >= 128.
Output: output/<sod>/<ds>/sam_mask_zoom_<method>/ in the same layout (scores.json copied), so tune2.py, fuse_eval.py,
and oracle.py read it with --prompt mask_zoom_<method>.

Modes:
  --tune: grid search of the refinement parameters on a seeded subset of the tuning images (MSOD + MSRA-B1K), by the
          mean per-image F of the three refined masks; writes results/dec10/refine/<sod>_<method>_grid.json.
  default: refine all images of --datasets with --params (JSON) or the tuned ones.

  python scripts/refine_sam_masks.py --sod-model samba --method crf --tune --workers 12
  python scripts/refine_sam_masks.py --sod-model samba --method crf --datasets MSOD MSRA-B1K DUTS-TE --workers 12
"""
import argparse
import itertools
import json
import shutil
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from sodsam import data, metrics
from sodsam.dense_crf import dense_crf

SRC = "sam_mask_zoom"
OUT = Path(__file__).resolve().parents[1] / "results" / "dec10" / "refine"
GRID = {"crf": [dict(sxy_b=s, srgb=r, compat_b=c) for s, r, c in itertools.product((30, 60, 90), (3, 5, 10, 20), (3, 6))],
        "gc": [dict(lam=l, sigma=s) for l, s in itertools.product((0.0, 0.5, 1, 2, 5, 10), (5, 10, 20, 40))]}
EPS = 1e-5


def graph_cut(img, prob, lam, sigma):
    import maxflow
    p = np.clip(prob.astype(np.float64) / 255.0, EPS, 1 - EPS)
    if lam == 0:
        return prob >= 128
    c = img.astype(np.float64)
    w_r = lam * np.exp(-((c[:, 1:] - c[:, :-1]) ** 2).sum(-1) / (2 * sigma ** 2))     # (H, W-1)
    w_d = lam * np.exp(-((c[1:] - c[:-1]) ** 2).sum(-1) / (2 * sigma ** 2))           # (H-1, W)
    h, w = prob.shape
    g = maxflow.Graph[float]()
    ids = g.add_grid_nodes((h, w))
    right = np.zeros((h, w)); right[:, :-1] = w_r
    down = np.zeros((h, w)); down[:-1] = w_d
    g.add_grid_edges(ids, weights=right, structure=np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]]), symmetric=True)
    g.add_grid_edges(ids, weights=down, structure=np.array([[0, 0, 0], [0, 0, 0], [0, 1, 0]]), symmetric=True)
    # source side = salient: cost of label 1 is -log p (paid on the sink edge), of label 0 is -log(1-p)
    g.add_grid_tedges(ids, -np.log(1 - p), -np.log(p))
    g.maxflow()
    return ~g.get_grid_segments(ids)                                                  # True = source side


def refine(img, prob, method, prm):
    """(refined mask bool, refined probability uint8)."""
    if method == "crf":
        q = dense_crf(img, prob, sxy_b=prm["sxy_b"], srgb=prm["srgb"], compat_b=prm["compat_b"])
        return q >= 128, q
    m = graph_cut(img, prob, prm["lam"], prm["sigma"])
    return m, prob


def _probs(sod, ds, id_):
    d = data.run_dir(sod, ds, SRC)
    return [data.read_png(d / f"{id_}_{k}_p.png") for k in (1, 2, 3)]


def _score_image(job, sod, method, grid):
    ds, id_ = job
    img, gt = data.load_image(ds, id_), data.load_gt(ds, id_)
    probs = _probs(sod, ds, id_)
    out = []
    for prm in [None] + grid:                                     # None: SAM's own masks
        f = []
        for p in probs:
            m = (p >= 128) if prm is None else refine(img, p, method, prm)[0]
            f.append(float(metrics.f_curve(m.astype(np.uint8) * 255, gt)[0]))
        out.append(float(np.mean(f)))
    return out


def _refine_image(id_, sod, ds, method, prm, dst):
    img = data.load_image(ds, id_)
    for k, p in enumerate(_probs(sod, ds, id_), 1):
        m, q = refine(img, p, method, prm)
        data.write_png(dst / f"{id_}_{k}.png", m.astype(np.uint8) * 255)
        data.write_png(dst / f"{id_}_{k}_p.png", q)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", required=True)
    ap.add_argument("--method", required=True, choices=["crf", "gc"])
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--n-tune", type=int, default=300)
    ap.add_argument("--datasets", nargs="+", default=["MSOD", "MSRA-B1K"] + data.EVAL_DATASETS)
    ap.add_argument("--params", default=None, help="JSON; default: the tuned ones")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    gfile = OUT / f"{args.sod_model}_{args.method}_grid.json"
    if args.tune:
        jobs = [(ds, i) for ds in ("MSOD", "MSRA-B1K") for i in data.list_ids(ds)]
        rng = np.random.default_rng(0)
        jobs = [jobs[j] for j in sorted(rng.choice(len(jobs), size=min(args.n_tune, len(jobs)), replace=False))]
        grid = GRID[args.method]
        with Pool(args.workers) as pool:
            S = np.array(pool.map(partial(_score_image, sod=args.sod_model, method=args.method, grid=grid), jobs,
                                  chunksize=4))
        mean = S.mean(0)
        best = int(np.argmax(mean[1:]))
        res = {"n": len(jobs), "sam_own": float(mean[0]), "grid": [{**g, "F": float(v)} for g, v in zip(grid, mean[1:])],
               "best": grid[best], "best_F": float(mean[1 + best])}
        gfile.write_text(json.dumps(res, indent=1))
        print(f"{args.sod_model} {args.method}: SAM's own masks {mean[0]:.4f}, best {grid[best]} {mean[1 + best]:.4f}")
        return
    prm = json.loads(args.params) if args.params else json.loads(gfile.read_text())["best"]
    print("params", prm, flush=True)
    with Pool(args.workers) as pool:
        for ds in args.datasets:
            dst = data.run_dir(args.sod_model, ds, f"{SRC}_{args.method}")
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy(data.run_dir(args.sod_model, ds, SRC) / "scores.json", dst / "scores.json")
            ids = data.list_ids(ds)[: args.limit]
            n = sum(pool.map(partial(_refine_image, sod=args.sod_model, ds=ds, method=args.method, prm=prm, dst=dst),
                             ids, chunksize=8))
            print(ds, n, flush=True)
    (OUT / f"{args.sod_model}_{args.method}_params.json").write_text(json.dumps(prm))


if __name__ == "__main__":
    main()
