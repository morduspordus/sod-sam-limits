"""Paired bootstrap intervals for the outline comparison of Table 5 (Dec 9 reviews).

From the per-image records of review2.py (results/review2/<sod>_<ds>.pkl) and the thresholds it chose on the
tuning images (report_<sod>.json "thr_tuned", per map and measure), per benchmark and measure (trimap IoU in the
5 px band, boundary F): the mean of each map at its tuned threshold and at 1/2, and the paired differences
  pmean_tuned - sod_tuned   SAM's mean probability map vs the SOD map, both at thresholds tuned the same way
  pmean_tuned - sod_t128    the comparison of the first version of Table 5 (SOD map at 1/2)
  p1_tuned - sod_tuned      SAM's most confident probability map vs the SOD map, both tuned
with 95% intervals over 2000 resamples of the images (rng 0). Images with an empty GT are left out, as in Table 5.

  python -I scripts/outline_ci.py
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from sodsam import data

R2 = Path(__file__).resolve().parents[1] / "results" / "review2"
PAIRS = {"pmean_tuned-sod_tuned": (("sam_pmean", "tuned"), ("sod", "tuned")),
         "pmean_tuned-sod_t128": (("sam_pmean", "tuned"), ("sod", 128)),
         "p1_tuned-sod_tuned": (("sam_p1", "tuned"), ("sod", "tuned"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["samba", "selfreformer"])
    ap.add_argument("--out", default="outline_ci.json")
    args = ap.parse_args()
    out = {}
    rng = np.random.default_rng(0)
    for m in args.models:
        thr = json.loads((R2 / f"report_{m}.json").read_text())["thr_tuned"]
        out[m] = {"thr_tuned": thr}
        for ds in data.EVAL_DATASETS:
            recs = [r for r in pickle.load(open(R2 / f"{m}_{ds}.pkl", "rb"))["records"] if not r["gt_empty"]]
            res = {"n": len(recs)}
            for meas in ("tiou5", "bf"):
                def vals(key, t):
                    t = thr[key][meas] if t == "tuned" else t
                    return np.array([r["bnd"][key][t][meas] for r in recs])
                res[meas] = {f"{k}_{t}": float(vals(k, t).mean())
                             for k in ("sod", "sam_pmean", "sam_p1") for t in ("tuned", 128)}
                for name, (a, b) in PAIRS.items():
                    d = vals(*a) - vals(*b)
                    idx = rng.integers(0, len(d), size=(2000, len(d)))
                    boot = d[idx].mean(1)
                    res[meas][name] = {"mean": float(d.mean()), "ci": [float(np.percentile(boot, 2.5)),
                                                                      float(np.percentile(boot, 97.5))]}
            out[m][ds] = res
            print(f"{m:12s} {ds:9s} " + " | ".join(
                f"{meas} sod {res[meas]['sod_tuned']:.3f}/{res[meas]['sod_128']:.3f} pmean {res[meas]['sam_pmean_tuned']:.3f} "
                f"d {res[meas]['pmean_tuned-sod_tuned']['mean']:+.3f} [{res[meas]['pmean_tuned-sod_tuned']['ci'][0]:+.3f}, "
                f"{res[meas]['pmean_tuned-sod_tuned']['ci'][1]:+.3f}]" for meas in ("tiou5", "bf")), flush=True)
    (R2 / args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
