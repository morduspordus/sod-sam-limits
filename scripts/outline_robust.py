"""Robustness of the outline comparison of Table 5 (round-4 reviews): other tolerances and Boundary IoU.

Per image of the five benchmarks (non-empty GT), the SOD map and the mean of SAM's three probability maps (zoom-in
prompt) are binarized at the thresholds that review2.py chose on the tuning images (report_<sod>.json "thr_tuned":
the trimap-IoU thresholds for the band measures, the BF thresholds for the BF tolerances), and scored by
  BF@k        boundary F-measure with a tolerance of k = 1, 2, 3, 5, 8 px (BF@3 is Table 5's BF)
  tIoU@w      IoU within w = 2, 3, 5, 10 px of the GT contour (tIoU@5 is Table 5's trimap IoU)
  BIoU@d      Boundary IoU (Cheng et al. 2021): IoU of the inner bands of width d of the GT and of the mask,
              d = 3 px and d = 2% of the image diagonal (symmetric in GT and prediction)
The paired difference SAM mean probability - SOD map gets a 95% bootstrap interval over images (2000, rng 0).
Writes results/review2/outline_robust.json.

  python -I scripts/outline_robust.py --workers 12
"""
import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import numpy as np

from review_eval import contour, dist_to, levels
from sodsam import data, pipeline

R2 = Path(__file__).resolve().parents[1] / "results" / "review2"
BF_TOL = (1, 2, 3, 5, 8)
BANDS = (2, 3, 5, 10)


def bf(P, G, dG, k):
    bP = contour(P)
    bG = dG == 0
    if not bP.any() or not bG.any():
        return 1.0 if bP.any() == bG.any() else 0.0
    prec = float((dG[bP] <= k).mean())
    rec = float((dist_to(bP)[bG] <= k).mean())
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def tiou(P, G, dG, w):
    band = dG <= w
    u = ((P | G) & band).sum()
    return float(((P & G) & band).sum() / u) if u else 1.0


def inner_band(M, d):
    """Pixels of M within distance d of M's boundary (Boundary IoU's M_d ∩ M)."""
    if not M.any():
        return M
    inside = cv2.distanceTransform(np.pad(M, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    return M & (inside <= d)


def biou(P, G, d):
    a, b = inner_band(G, d), inner_band(P, d)
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def scores(P, G, dG):
    out = {f"BF@{k}": bf(P, G, dG, k) for k in BF_TOL}
    out.update({f"tIoU@{w}": tiou(P, G, dG, w) for w in BANDS})
    diag = float(np.hypot(*G.shape))
    out["BIoU@3"] = biou(P, G, 3)
    out["BIoU@2%"] = biou(P, G, 0.02 * diag)
    return out


def _image(id_, sod_model, ds, thr):
    inp = pipeline.load_inputs(sod_model, ds, "mask_zoom", id_)
    G = inp["gt"].astype(bool)
    if not G.any():
        return None
    dG = dist_to(contour(G))
    sod = levels(inp["sod"])
    pm = np.round(np.mean([p.astype(np.float64) for p in inp["probs"]], axis=0))
    res = {}
    for name, m, t_band, t_bf in (("sod", sod, thr["sod"]["tiou5"], thr["sod"]["bf"]),
                                  ("pmean", pm, thr["sam_pmean"]["tiou5"], thr["sam_pmean"]["bf"])):
        sb, sf = scores(m >= t_band, G, dG), scores(m >= t_bf, G, dG)
        res[name] = {k: (sf[k] if k.startswith("BF") else sb[k]) for k in sb}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["samba", "selfreformer"])
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    out = {}
    for m in args.models:
        thr = json.loads((R2 / f"report_{m}.json").read_text())["thr_tuned"]
        out[m] = {"thr_tuned": thr}
        for ds in data.EVAL_DATASETS:
            with Pool(args.workers) as pool:
                recs = [r for r in pool.map(partial(_image, sod_model=m, ds=ds, thr=thr), data.list_ids(ds),
                                            chunksize=16) if r]
            res = {"n": len(recs)}
            for k in recs[0]["sod"]:
                dif = np.array([r["pmean"][k] - r["sod"][k] for r in recs])
                boot = dif[rng.integers(0, len(dif), size=(2000, len(dif)))].mean(1)
                res[k] = {"sod": float(np.mean([r["sod"][k] for r in recs])),
                          "pmean": float(np.mean([r["pmean"][k] for r in recs])), "diff": float(dif.mean()),
                          "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
            out[m][ds] = res
            print(m, ds, " ".join(f"{k} {v['diff']:+.3f}{'*' if v['ci'][0] > 0 or v['ci'][1] < 0 else ''}"
                                  for k, v in res.items() if k != "n"), flush=True)
    (R2 / "outline_robust.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
