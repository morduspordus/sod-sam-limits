"""Dec 23 (draft7 review, minor 3.5): how each measure treats a binary map against a soft one.

The vote outputs a binary mask, while the SOD map, the head, and dense CRF are soft. For an SOD model's own map, we
compare its scores soft and binarized once per benchmark at its F^max threshold (metrics.f_curve convention: min-max
normalized, 256 levels, the mask is x >= 255 - k for the peak index k). The difference is the bias that binarizing
alone gives each measure, with the same mask that F^max scores.
Writes results/dec23_binary_bias/<model>.json.

  python -I scripts/dec23_binary_bias.py --workers 12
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
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]


def _load(id_, ds, model):
    gt = data.load_gt(ds, id_)
    m = data.read_png(data.run_dir(model, ds, "sod") / f"{id_}.png")
    assert m.shape == gt.shape, (id_, m.shape, gt.shape)
    return m, gt


def _soft(id_, ds, model):
    m, gt = _load(id_, ds, model)
    return metrics.image_scores(m, gt)


def _binary(id_, ds, model, k):
    m, gt = _load(id_, ds, model)
    x = (metrics._minmax(m) * 255).astype(np.uint8)
    b = np.where(x >= 255 - k, 255, 0).astype(np.uint8)
    return metrics.image_scores(b, gt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["samba", "selfreformer"])
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    od = ROOT / "results" / "dec23_binary_bias"
    od.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool:
        for model in args.models:
            res = {}
            for ds in BENCH:
                ids = data.list_ids(ds)
                soft = pool.map(partial(_soft, ds=ds, model=model), ids, chunksize=16)
                curve = np.mean([s["f_curve"] for s in soft if s["f_curve"] is not None], axis=0)
                k = int(curve.argmax())
                binr = pool.map(partial(_binary, ds=ds, model=model, k=k), ids, chunksize=16)
                a, b = metrics.aggregate(soft), metrics.aggregate(binr)
                # check: the binarized mask's F equals the soft map's F^max (same mask)
                fb = float(np.mean([s["f_curve"] for s in binr if s["f_curve"] is not None], axis=0)[0])
                assert abs(fb - a["Fmax"]) < 1e-9, (model, ds, fb, a["Fmax"])
                res[ds] = {"threshold": 255 - k, "soft": a, "binary": b,
                           "diff": {m: b[m] - a[m] for m in ("Fmax", "MAE", "S", "E")}}
                print(model, ds, 255 - k, {m: round(v, 4) for m, v in res[ds]["diff"].items()}, flush=True)
            (od / f"{model}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
