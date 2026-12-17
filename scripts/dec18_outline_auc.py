"""Threshold-free outline measure (Dec 18 CVIU review, M2): mean over the 11 common thresholds of tIoU and BF.

For every soft map, the per-image trimap IoU (5 px) and boundary F-measure (3 px) are averaged over the thresholds
THRESHOLDS = 32..250 of scripts/dec12_outline.py (an area under the threshold curve, no threshold is chosen). A binary
map (SAM's most confident mask) has the same value at every threshold. Records are those of dec12_outline.py:
results/review2/<tag>/<sod>_<ds>.pkl (tag p = the paper's zoom-in mask prompt). Paired differences over the
benchmark images with a non-empty ground truth, 95% intervals over 2000 bootstrap resamples (rng 0).

  python -I scripts/dec18_outline_auc.py --out results/dec18_outline_auc/outline_auc.json
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from sodsam import data

ROOT = Path(__file__).resolve().parents[1]
R2 = ROOT / "results" / "review2"
THRESHOLDS = (32, 64, 96, 128, 160, 192, 208, 221, 232, 243, 250)
MEAS = ("tiou5", "bf")
SOFT = ("sod", "sam_pmean", "sam_p1", "head", "head_mean")
BINARY = ("sam_conf", "gc")
PAIRS = (("sam_pmean", "sod"), ("sam_conf", "sod"), ("sam_p1", "sod"), ("head", "sod"), ("gc", "sod"))


def load(tag, m, ds):
    p = R2 / tag / f"{m}_{ds}.pkl"
    if not p.exists():
        return None
    with open(p, "rb") as fh:
        return pickle.load(fh)


def ci(d, rng, b=2000):
    idx = rng.integers(0, len(d), size=(b, len(d)))
    boot = d[idx].mean(1)
    return {"mean": float(d.mean()), "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def auc(r, key, meas):
    b = r["bnd"][key]
    if key in BINARY:
        return b[meas]
    return float(np.mean([b[t][meas] for t in THRESHOLDS]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["samba", "selfreformer"])
    ap.add_argument("--tag", default="p")
    ap.add_argument("--out", default=str(ROOT / "results" / "dec18_outline_auc" / "outline_auc.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {"tag": args.tag, "thresholds": THRESHOLDS, "n_boot": 2000, "rng": 0}
    for m in args.models:
        R = res.setdefault(m, {})
        for ds in data.EVAL_DATASETS:
            d = load(args.tag, m, ds)
            if d is None:
                continue
            recs = [r for r in d["records"] if not r["gt_empty"]]
            keys = [k for k in SOFT + BINARY if k in recs[0]["bnd"]]
            out = {"n": len(recs), "mean": {}, "diff": {}}
            vec = {(k, meas): np.array([auc(r, k, meas) for r in recs]) for k in keys for meas in MEAS}
            for k in keys:
                for meas in MEAS:
                    out["mean"][f"{k}_{meas}"] = float(vec[(k, meas)].mean())
            for a, b in PAIRS:
                if a in keys and b in keys:
                    out["diff"][f"{a}-{b}"] = {meas: ci(vec[(a, meas)] - vec[(b, meas)], rng) for meas in MEAS}
            R[ds] = out
            line = f"{m:12s} {ds:9s} n={len(recs):5d}"
            for a in ("sam_pmean", "sam_conf"):
                for meas in MEAS:
                    x = out["diff"][f"{a}-sod"][meas]
                    line += f" | {a[4:]}-sod {meas} {x['mean']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]"
            print(line, flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
