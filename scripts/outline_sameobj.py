"""The outline comparison of Table 5 / Table S44 on images where both masks segment the same object (Dec 10 reviews).

The reviewers' point: the boundary measures mix region errors (a mask that covers another object or a different part
has contour pixels far from the true contour) with errors of the outline itself. Here every image keeps the
per-image scores of outline_robust.py (same thresholds: review2.py's thr_tuned; same measures BF@k, tIoU@w, BIoU)
for the SOD map and the mean of SAM's three probability maps, together with
  iou_sod, iou_sam   region IoU with the ground truth of each mask (at the trimap-IoU threshold)
  iou_pair           IoU of the two masks with each other
and the comparison is repeated on subsets:
  all                every image with a non-empty ground truth (must reproduce outline_robust.json)
  gt>=t              both masks have IoU >= t with the ground truth, t = 0.80, 0.90, 0.95 (the same, correct object)
  pair>=0.90         the two masks agree with each other (IoU >= 0.9), whatever the ground truth
On each subset: n, the mean of each map, the paired difference SAM - SOD with a 95% bootstrap interval (2000, rng 0).
The thresholds are those chosen on the tuning images for all images; the subsets only select images.
Writes results/review2/outline_sameobj.json.

  python -I scripts/outline_sameobj.py --workers 32
"""
import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from outline_robust import scores
from review_eval import contour, dist_to, levels
from sodsam import data, pipeline

R2 = Path(__file__).resolve().parents[1] / "results" / "review2"
SUBSETS = {"all": None, "gt>=0.80": ("gt", 0.80), "gt>=0.90": ("gt", 0.90), "gt>=0.95": ("gt", 0.95),
           "pair>=0.90": ("pair", 0.90)}


def _iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def _image(id_, sod_model, ds, thr):
    """outline_robust._image plus the region IoUs (the binarizations are identical)."""
    inp = pipeline.load_inputs(sod_model, ds, "mask_zoom", id_)
    G = inp["gt"].astype(bool)
    if not G.any():
        return None
    dG = dist_to(contour(G))
    sod = levels(inp["sod"])
    pm = np.round(np.mean([p.astype(np.float64) for p in inp["probs"]], axis=0))
    res, band = {}, {}
    for name, m, t_band, t_bf in (("sod", sod, thr["sod"]["tiou5"], thr["sod"]["bf"]),
                                  ("pmean", pm, thr["sam_pmean"]["tiou5"], thr["sam_pmean"]["bf"])):
        band[name] = m >= t_band
        sb, sf = scores(band[name], G, dG), scores(m >= t_bf, G, dG)
        res[name] = {k: (sf[k] if k.startswith("BF") else sb[k]) for k in sb}
    res["iou_sod"] = _iou(band["sod"], G)
    res["iou_sam"] = _iou(band["pmean"], G)
    res["iou_pair"] = _iou(band["sod"], band["pmean"])
    res["id"] = id_
    return res


def keep(r, rule):
    if rule is None:
        return True
    kind, t = rule
    if kind == "gt":
        return r["iou_sod"] >= t and r["iou_sam"] >= t
    return r["iou_pair"] >= t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["samba", "selfreformer"])
    ap.add_argument("--datasets", nargs="+", default=data.EVAL_DATASETS)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N ids per dataset")
    ap.add_argument("--out", default="outline_sameobj.json")
    args = ap.parse_args()
    out = {}
    for m in args.models:
        thr = json.loads((R2 / f"report_{m}.json").read_text())["thr_tuned"]
        out[m] = {"thr_tuned": thr}
        for ds in args.datasets:
            with Pool(args.workers) as pool:
                recs = [r for r in pool.map(partial(_image, sod_model=m, ds=ds, thr=thr),
                                            data.list_ids(ds)[:args.limit], chunksize=16) if r]
            res = {"n_all": len(recs)}
            for sname, rule in SUBSETS.items():
                rng = np.random.default_rng(0)  # per subset; "all" reproduces outline_robust's means (its CIs
                                                # differ slightly: that script runs one generator over all sets)
                sub = [r for r in recs if keep(r, rule)]
                block = {"n": len(sub), "share": len(sub) / max(len(recs), 1)}
                if len(sub) >= 2:
                    for k in sub[0]["sod"]:
                        dif = np.array([r["pmean"][k] - r["sod"][k] for r in sub])
                        boot = dif[rng.integers(0, len(dif), size=(2000, len(dif)))].mean(1)
                        block[k] = {"sod": float(np.mean([r["sod"][k] for r in sub])),
                                    "pmean": float(np.mean([r["pmean"][k] for r in sub])),
                                    "diff": float(dif.mean()),
                                    "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
                res[sname] = block
                if len(sub) >= 2:
                    print(f"{m} {ds} {sname:10s} n={len(sub):5d} ({block['share']:.0%}) " + " ".join(
                        f"{k} {v['diff']:+.3f}{'*' if v['ci'][0] > 0 or v['ci'][1] < 0 else ''}"
                        for k, v in block.items() if isinstance(v, dict)), flush=True)
            res["per_image"] = [{"id": r["id"], "iou_sod": r["iou_sod"], "iou_sam": r["iou_sam"],
                                 "iou_pair": r["iou_pair"]} for r in recs]
            out[m][ds] = res
    (R2 / args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
