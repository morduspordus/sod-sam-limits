"""Dec 17 CVIU review: is SAM's outline deficit (Table tab:outline) a contour convention? Per-image records.

For one SOD model and the paper's prompt (mask_zoom, records tag "p"), per image with a non-empty GT, five binary masks
  conf        SAM's most confident mask (SAM's own threshold)
  pm_tiou5    SAM's mean probability map at its tIoU-tuned threshold   (thresholds of dec12_outline.tune_thresholds
  pm_bf       SAM's mean probability map at its BF-tuned threshold       on the "p" records of data.TUNE_DATASETS,
  sod_tiou5   the SOD map (review_eval.levels) at its tIoU-tuned thr.    asserted equal to the paper's
  sod_bf      the SOD map at its BF-tuned threshold                      results/review2/dec12_outline_p.json)
are shifted by a Euclidean-disk erosion (r < 0) or dilation (r > 0) of |r| px, r in -6..6 (exact: distance transforms;
the image border is not background, so a mask touching it is not eroded from there), and scored with review2.bscores
(tIoU within 5 px, BF with 3 px tolerance, BF precision / recall; the evaluator of Table tab:outline).
On the benchmarks also the signed offset of each unshifted mask's contour pixels (pixels of the mask with a
4-neighbour outside it) to the GT contour: outside GT +d (d = distance to the nearest GT pixel), inside GT 1 - d
(d = distance to the nearest non-GT pixel), so a mask equal to the GT has offset 0 and a 1-px dilation of it +1.
Stored per image: the counts of the offsets rounded to 0.01 px, their mean, and the fraction > 0 (outside GT).

  .venv/Scripts/python -I scripts/dec17_morph.py --sod-model samba --workers 12
Records: results/dec17_morph/records/<sod>_<ds>.pkl; summary: scripts/dec17_morph_summary.py
"""
import argparse
import json
import pickle
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import numpy as np
from tqdm import tqdm

import dec12_outline
from review2 import bscores
from review_eval import contour, dist_to, levels
from sodsam import data, pipeline

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "dec17_morph" / "records"
RADII = tuple(range(-6, 7))
MASKS = ("conf", "pm_tiou5", "pm_bf", "sod_tiou5", "sod_bf")
PROMPT, TAG = "mask_zoom", "p"


def shifted(M):
    """{r: M eroded (r < 0) / dilated (r > 0) by a Euclidean disk of radius |r|} for r in RADII."""
    M = M.astype(bool)
    out = {0: M}
    if not M.any() or M.all():
        return {r: M for r in RADII}
    d_out = cv2.distanceTransform((~M).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)   # non-M px -> M
    d_in = cv2.distanceTransform(M.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)      # M px -> non-M
    for r in RADII:
        if r > 0:
            out[r] = M | (d_out <= r)
        elif r < 0:
            out[r] = d_in > -r
    return out


def offsets(P, G, d_toG, d_toBg):
    """Signed offsets of P's contour pixels to the GT contour (see the module docstring)."""
    inner = P & contour(P)
    if not inner.any():
        return None
    o = np.where(G[inner], 1.0 - d_toBg[inner], d_toG[inner])
    v, c = np.unique(np.round(o, 2), return_counts=True)
    return {"vals": v.astype(np.float32), "cnt": c.astype(np.int32), "n": int(o.size), "mean": float(o.mean()),
            "out": float((o > 0).mean()), "mean_near10": float(o[np.abs(o) <= 10].mean()) if (np.abs(o) <= 10).any()
            else float("nan")}


def _image(id_, sod_model, ds, thr, bench):
    inp = pipeline.load_inputs(sod_model, ds, PROMPT, id_, _image.scores)
    G = inp["gt"].astype(bool)
    rec = {"id": id_, "gt_empty": not G.any()}
    if not G.any():
        return rec
    dG = dist_to(contour(G))
    sam = [m.astype(bool) for m in inp["sam"]]
    k_conf = int(np.argmax(inp["scores"]))
    pmean = np.round(np.mean([p.astype(np.float64) for p in inp["probs"]], axis=0)).astype(np.uint8)
    x = levels(inp["sod"])
    masks = {"conf": sam[k_conf], "pm_tiou5": pmean >= thr["sam_pmean"]["tiou5"], "pm_bf": pmean >= thr["sam_pmean"]["bf"],
             "sod_tiou5": x >= thr["sod"]["tiou5"], "sod_bf": x >= thr["sod"]["bf"]}
    rec["m"] = {}
    for k, M in masks.items():
        sh = shifted(M)
        rec["m"][k] = np.array([[bscores(sh[r], G, dG)[q] for q in dec12_outline.MEAS] for r in RADII], np.float64)
    if bench:
        d_toG = cv2.distanceTransform((~G).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        d_toBg = cv2.distanceTransform(G.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        rec["off"] = {k: offsets(M, G, d_toG, d_toBg) for k, M in masks.items()}
    return rec


def _init(scores):
    _image.scores = scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", required=True)
    ap.add_argument("--datasets", nargs="+", default=data.EVAL_DATASETS + data.TUNE_DATASETS)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    m = args.sod_model
    thr = dec12_outline.tune_thresholds(TAG, m, ["sod", "sam_pmean"])
    paper = json.loads((ROOT / "results" / "review2" / "dec12_outline_p.json").read_text())["p"][m]["thr_tuned"]
    for k in ("sod", "sam_pmean"):
        assert thr[k] == paper[k], (k, thr[k], paper[k])
    print(f"{m}: tuned thresholds {thr}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for ds in args.datasets:
        ids = data.list_ids(ds)
        scores = pipeline.load_scores(m, ds, PROMPT)
        f = partial(_image, sod_model=m, ds=ds, thr=thr, bench=ds in data.EVAL_DATASETS)
        with Pool(args.workers, initializer=_init, initargs=(scores,)) as pool:
            recs = list(tqdm(pool.imap(f, ids, chunksize=8), total=len(ids), desc=f"{m} {ds}", mininterval=30))
        with open(OUT / f"{m}_{ds}.pkl", "wb") as fh:
            pickle.dump({"thr": thr, "radii": RADII, "meas": dec12_outline.MEAS, "records": recs}, fh)
        print(f"{m} {ds}: {len(recs)} images", flush=True)


if __name__ == "__main__":
    main()
