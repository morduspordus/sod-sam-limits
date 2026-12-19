"""Bootstrap intervals for the vote's share of the oracle's gain (Dec 18 CVIU review b, issue 4).

Per SOD model and benchmark, the per-image F curves of the SOD map, the tuned vote, and the per-image oracle over the
SOD map and SAM's three zoom-in masks (as scripts/dec18_headroom.py) are cached, then images are resampled (2000 paired
resamples, the same indices for every model, since all models see the same images). For each resample, Fmax of each
curve set is recomputed, giving the share (vote - SOD) / (oracle - SOD) per model, the mean share of the older models
(SelfReformer, U2-Net, U2-Netp) minus that of the recent ones (Samba, MDSAM, VSCode-S, VST++-B), and the smallest
older share minus the largest recent share. Percentile 95% intervals.

  python -I scripts/dec18_share_boot.py --workers 4
"""
import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from sodsam import data

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dec18_headroom import _image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OLDER = ("selfreformer", "u2net", "u2netp")
RECENT = ("samba", "mdsam", "vscode", "vstpp")
KEYS = ("sod", "vote", "oracle_all")


def curves(m, ds, pool, cache_dir):
    p = cache_dir / f"curves_{m}_{ds}.npz"
    if p.exists():
        z = np.load(p)
        return {k: z[k] for k in KEYS}
    per = list(pool.imap(partial(_image, sod_model=m, ds=ds), data.list_ids(ds), chunksize=16))
    c = {k: np.stack([r[k] for r in per]).astype(np.float32) for k in KEYS}
    np.savez_compressed(p, **c)
    return c


def share(c, w):
    f = {k: (w @ c[k]).max(axis=-1) for k in KEYS}
    return (f["vote"] - f["sod"]) / (f["oracle_all"] - f["sod"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--out", default=str(ROOT / "results" / "dec18_headroom" / "share_boot.json"))
    args = ap.parse_args()
    cache = ROOT / "results" / "dec18_headroom" / "curves"
    cache.mkdir(parents=True, exist_ok=True)
    res = {}
    with Pool(args.workers) as pool:
        for ds in data.EVAL_DATASETS:
            cs = {m: curves(m, ds, pool, cache) for m in OLDER + RECENT}
            n = len(next(iter(cs.values()))["sod"])
            rng = np.random.default_rng(0)
            idx = rng.integers(0, n, size=(args.B, n))
            w = np.zeros((args.B, n), np.float32)
            for b in range(args.B):
                w[b] = np.bincount(idx[b], minlength=n) / n
            point = {m: float(share(c, np.full((1, n), 1 / n, np.float32))[0]) for m, c in cs.items()}
            boot = {m: share(c, w) for m, c in cs.items()}
            older = np.mean([boot[m] for m in OLDER], axis=0)
            recent = np.mean([boot[m] for m in RECENT], axis=0)
            gap = np.min([boot[m] for m in OLDER], axis=0) - np.max([boot[m] for m in RECENT], axis=0)
            ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
            r = {"n": n, "point": point, "ci": {m: ci(boot[m]) for m in cs},
                 "mean_older_minus_recent": {"point": float(np.mean([point[m] for m in OLDER]) - np.mean([point[m] for m in RECENT])),
                                             "ci": ci(older - recent), "p_le0": float(np.mean(older - recent <= 0))},
                 "min_older_minus_max_recent": {"point": float(min(point[m] for m in OLDER) - max(point[m] for m in RECENT)),
                                                "ci": ci(gap), "p_le0": float(np.mean(gap <= 0))}}
            res[ds] = r
            print(ds, json.dumps(r["mean_older_minus_recent"]), json.dumps(r["min_older_minus_max_recent"]), flush=True)
            for m in cs:
                print(f"  {m:12s} {point[m]:.1%} [{r['ci'][m][0]:.1%}, {r['ci'][m][1]:.1%}]", flush=True)
            Path(args.out).write_text(json.dumps(res, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
