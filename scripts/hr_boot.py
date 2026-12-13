"""Paired bootstrap of F^max differences on a high-resolution benchmark, scored as hr_eval.py scores it (maps of
output/<sod>/<ds>-1k/<sub>/ resized to the full-resolution GT with hr_eval.to_gt_size). F^max is the maximum of the
mean F curve and is recomputed on each resample (2000 resamples, rng 0), as bootstrap_ci.py.

  python -I scripts/hr_boot.py --sod-model isnet --datasets DIS-TE1-1k ... --subs sod gc_hr_DIS-VD-1k gc_hq_DIS-VD-1k \
      --pairs gc_hq_DIS-VD-1k:sod gc_hq_DIS-VD-1k:gc_hr_DIS-VD-1k --out results/hr_boot_isnet_hq.json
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

from hr_eval import to_gt_size
from sodsam import data, metrics


def _curves(id_, sod_model, ds, subs):
    gt = data.load_gt(data.hr_parent(ds), id_)
    out = {}
    for s in subs:
        p = data.run_dir(sod_model, ds, s) / f"{id_}.png"
        if not p.exists():
            raise FileNotFoundError(p)
        out[s] = metrics.f_curve(to_gt_size(data.read_png(p), gt.shape), gt).astype(np.float64)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--subs", nargs="+", required=True)
    ap.add_argument("--pairs", nargs="+", required=True, help="a:b for F^max(a) - F^max(b)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = {}
    for ds in args.datasets:
        ids = data.list_ids(ds)
        with Pool(args.workers) as pool:
            cs = list(pool.imap(partial(_curves, sod_model=args.sod_model, ds=ds, subs=args.subs), ids, chunksize=2))
        C = {s: np.stack([c[s] for c in cs]) for s in args.subs}                  # images x 256
        fmax = {s: float(C[s].mean(0).max()) for s in args.subs}
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(ids), size=(args.b, len(ids)))
        boot = {s: np.array([C[s][i].mean(0).max() for i in idx]) for s in args.subs}
        R = {"n": len(ids), "Fmax": fmax}
        for p in args.pairs:
            a, b = p.split(":")
            d = boot[a] - boot[b]
            R[p] = {"diff": fmax[a] - fmax[b], "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
        res[ds] = R
        print(ds, json.dumps(R), flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
