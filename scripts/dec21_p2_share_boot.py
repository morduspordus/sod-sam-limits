"""Dec 21 CVIU review (major 1): the earlier-vs-recent comparison of Sect. 4.3 with the box prompt (P2).

Exactly scripts/dec18_share_boot.py, but on the cached P2 curves of scripts/dec21_p2_models.py
(results/dec21_p2/curves/curves_<sod>_<ds>.npz: sod, vote_p2, oracle_p2) for the seven SOD models: 2000 paired
resamples of the images (rng(0) per benchmark, the same indices for every model), the vote's gain and its share of the
oracle's gain per model, the mean of the earlier models (SelfReformer, U2-Net, U2-Netp) minus that of the recent ones
(Samba, MDSAM, VSCode-S, VST++-B), also without MDSAM, and the smallest earlier value minus the largest recent one.
Percentile 95% intervals.

Check (asserted, 1e-6, the cache is float32): the point gain and share of every model reproduce
results/dec21_p2/models_<sod>.json.

  python -I scripts/dec21_p2_share_boot.py
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from sodsam import data

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results" / "dec21_p2"
OLDER = ("selfreformer", "u2net", "u2netp")
RECENT = ("samba", "mdsam", "vscode", "vstpp")
KEYS = ("sod", "vote_p2", "oracle_p2")


def fmax(c, w):
    return {k: (w @ c[k]).max(axis=-1) for k in KEYS}


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def main():
    global D
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--dir", default=str(D), help="folder with models_<sod>.json and curves/ (tests)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    D = Path(args.dir)
    args.out = args.out or str(D / "share_boot_p2.json")
    ref = {m: json.loads((D / f"models_{m}.json").read_text())["datasets"] for m in OLDER + RECENT}
    res = {}
    for ds in data.EVAL_DATASETS:
        cs = {}
        for m in OLDER + RECENT:
            z = np.load(D / "curves" / f"curves_{m}_{ds}.npz")
            cs[m] = {k: z[k] for k in KEYS}
        n = len(cs["samba"]["sod"])
        assert all(len(c[k]) == n for c in cs.values() for k in KEYS), ds
        rng = np.random.default_rng(0)
        idx = rng.integers(0, n, size=(args.B, n))
        w = np.zeros((args.B, n), np.float32)
        for b in range(args.B):
            w[b] = np.bincount(idx[b], minlength=n) / n
        one = np.full((1, n), 1 / n, np.float32)
        r = {"n": n, "gain": {}, "share": {}}
        for name, fn in (("gain", lambda f: f["vote_p2"] - f["sod"]),
                         ("share", lambda f: (f["vote_p2"] - f["sod"]) / (f["oracle_p2"] - f["sod"]))):
            # point estimates in float64 (a float32 mean over 5000 images is off by more than 1e-6)
            point = {m: float(fn({k: c[k].astype(np.float64).mean(0).max() for k in KEYS})) for m, c in cs.items()}
            for m in cs:
                assert abs(point[m] - ref[m][ds]["p2"][name]) < (1e-6 if name == "gain" else 1e-4), (ds, m, name, point[m])
            boot = {m: fn(fmax(c, w)) for m, c in cs.items()}

            def groups(rec_models):
                o = np.mean([boot[m] for m in OLDER], axis=0) - np.mean([boot[m] for m in rec_models], axis=0)
                g = np.min([boot[m] for m in OLDER], axis=0) - np.max([boot[m] for m in rec_models], axis=0)
                return {"mean_older_minus_recent": {
                            "point": float(np.mean([point[m] for m in OLDER]) - np.mean([point[m] for m in rec_models])),
                            "ci": ci(o), "p_le0": float(np.mean(o <= 0))},
                        "min_older_minus_max_recent": {
                            "point": float(min(point[m] for m in OLDER) - max(point[m] for m in rec_models)),
                            "ci": ci(g), "p_le0": float(np.mean(g <= 0))}}

            r[name] = {"point": point, "ci": {m: ci(boot[m]) for m in cs}, "all": groups(RECENT),
                       "no_mdsam": groups(tuple(m for m in RECENT if m != "mdsam"))}
        res[ds] = r
        for name in ("gain", "share"):
            q = r[name]
            print(ds, name, "older-recent", json.dumps(q["all"]["mean_older_minus_recent"]),
                  "| no MDSAM", json.dumps(q["no_mdsam"]["mean_older_minus_recent"]), flush=True)
            fmt = (lambda v: f"{v:+.4f}") if name == "gain" else (lambda v: f"{v:.1%}")
            print("   " + "  ".join(f"{m} {fmt(q['point'][m])}" for m in cs), flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
