"""Three statistics asked for by the Dec 12 reviews, for Samba on the five benchmarks (stored maps only):

  near     IJCV W4: by the SOD map's error type (records' 'cat', the paper's types), the share of the wrong pixels of
           the SOD mask at its F^max threshold (review2 records' 'thr') within 3, 5 and 10 px of the ground-truth contour
  vote     TPAMI 11: pixels on which the vote (gc_zoom) differs from the Samba mask at its F^max threshold and at 1/2,
           split into added and removed, as shares of the image and of the Samba mask
  clip     TPAMI 13: share of the Samba mask's pixels (s >= 1/2, s the max-normalized map) with s >= 254/255, the
           clipping limit of the vote's logit; where no SAM mask covers a pixel the vote keeps only these

  python -I scripts/dec12b_stats.py --out results/review2/dec12b_stats.json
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
import numpy as np

from review_eval import contour, dist_to, levels
from sodsam import data

ROOT = Path(__file__).resolve().parents[1]
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]


def _one(rec, ds, thr):
    id_ = rec["id"]
    G = data.load_gt(ds, id_).astype(bool)
    sod = data.read_png(data.run_dir("samba", ds, "sod") / f"{id_}.png")
    gc = data.read_png(data.run_dir("samba", ds, "gc_zoom") / f"{id_}.png") > 0
    assert sod.shape == G.shape == gc.shape, (ds, id_)
    S = levels(sod) >= thr
    s = sod.astype(np.float64) / max(sod.max(), 1)
    S5 = s >= .5
    dG = dist_to(contour(G))
    W = S != G
    out = {"cat": rec["cat"], "wrong": int(W.sum()),
           "near3": int((W & (dG <= 3)).sum()), "near5": int((W & (dG <= 5)).sum()), "near10": int((W & (dG <= 10)).sum()),
           "px": G.size, "S": int(S.sum()), "S5": int(S5.sum()),
           "add_t": int((gc & ~S).sum()), "rem_t": int((S & ~gc).sum()),
           "add_5": int((gc & ~S5).sum()), "rem_5": int((S5 & ~gc).sum()),
           "clip": int((S5 & (s >= 254 / 255)).sum())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = {}
    for ds in BENCH:
        d = pickle.load(open(ROOT / "results" / "review2" / f"samba_{ds}.pkl", "rb"))
        recs = [r for r in d["records"] if not r["gt_empty"]]
        with Pool(args.workers) as pool:
            rs = list(pool.imap(partial(_one, ds=ds, thr=d["thr"]), recs, chunksize=8))
        R = {"thr": d["thr"], "n": len(rs), "near_by_type": {}}
        for c in sorted({r["cat"] for r in rs}):
            g = [r for r in rs if r["cat"] == c]
            w = sum(r["wrong"] for r in g)
            R["near_by_type"][c] = {"n": len(g), **{k: sum(r[k] for r in g) / max(w, 1) for k in ("near3", "near5", "near10")}}
        w = sum(r["wrong"] for r in rs)
        R["near_all"] = {k: sum(r[k] for r in rs) / w for k in ("near3", "near5", "near10")}
        px = sum(r["px"] for r in rs)
        R["vote"] = {"add_t_img": sum(r["add_t"] for r in rs) / px, "rem_t_img": sum(r["rem_t"] for r in rs) / px,
                     "add_t_mask": sum(r["add_t"] for r in rs) / sum(r["S"] for r in rs),
                     "rem_t_mask": sum(r["rem_t"] for r in rs) / sum(r["S"] for r in rs),
                     "add_5_mask": sum(r["add_5"] for r in rs) / sum(r["S5"] for r in rs),
                     "rem_5_mask": sum(r["rem_5"] for r in rs) / sum(r["S5"] for r in rs)}
        R["clip_share"] = sum(r["clip"] for r in rs) / sum(r["S5"] for r in rs)
        res[ds] = R
        print(ds, json.dumps({"thr": R["thr"], "near_all": R["near_all"],
                              "near_by_type": {c: {k: round(v, 3) for k, v in x.items()} for c, x in R["near_by_type"].items()},
                              "vote": {k: round(v, 4) for k, v in R["vote"].items()}, "clip": round(R["clip_share"], 3)}),
              flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
