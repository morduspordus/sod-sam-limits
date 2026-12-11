"""Tuned binarization threshold of the SOD map for the generic refiners (Dec 10 reviews, TVC W4).

The refiners of Table 3 (run_cascadepsp.py, run_samrefiner.py) start from the SOD map binarized at 127/255 of its
maximum. Here the threshold is chosen on the tuning images of the ablations (MSOD + MSRA-B1K after the duplicate
removal, 1217 images) as the one that maximizes the mean per-image F (beta^2 = 0.3) of the binarized SOD map, i.e.
the argmax of the pooled F curve of metrics.f_curve. The binarization is that of the metrics: the map min-max
normalized, times 255, truncated to uint8, pixel >= T (coarse_mask below, used by run_refiners_tuned.py).

  python scripts/refiner_threshold.py --sod-models samba selfreformer
writes results/dec10/refiners/thresholds.json
"""
import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from sodsam import data, metrics

ROOT = Path(__file__).resolve().parents[1]
TUNE = ["MSOD", "MSRA-B1K"]


def coarse_mask(sod, t):
    """Binary mask (bool) of the SOD map at threshold t of the metrics' 0..255 scale (min-max normalized map)."""
    return (metrics._minmax(sod.astype(np.float64)) * 255).astype(np.uint8) >= t


def _curve(id_, ds, sod_model):
    s = data.read_png(data.run_dir(sod_model, ds, "sod") / f"{id_}.png")
    return metrics.f_curve(s, data.load_gt(ds, id_))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-models", nargs="+", default=["samba", "selfreformer"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = {}
    with Pool(args.workers) as pool:
        for m in args.sod_models:
            curves, n = [], {}
            for ds in TUNE:
                ids = data.list_ids(ds)
                c = pool.map(partial(_curve, ds=ds, sod_model=m), ids, chunksize=16)
                curves += c
                n[ds] = len(ids)
            mean = np.mean(curves, axis=0)          # index i <-> threshold 255 - i
            i = int(np.argmax(mean))
            out[m] = {"threshold": 255 - i, "F_tune": float(mean[i]), "F_at_127": float(mean[255 - 127]),
                      "n": n, "curve": [float(v) for v in mean]}
            print(f"{m}: T = {255 - i} (F {mean[i]:.4f}; at 127: {mean[255 - 127]:.4f}; n {n})", flush=True)
    p = ROOT / "results" / "dec10" / "refiners"
    p.mkdir(parents=True, exist_ok=True)
    (p / "thresholds.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
