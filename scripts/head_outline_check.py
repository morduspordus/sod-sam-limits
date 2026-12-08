"""Does the fusion head's better outline need SAM? Boundary measures (review2.bscores) of the head and of the
head retrained without each input group (output/<sod>_hz_nosam, _noimg, _nosod), at the thresholds of
THRESHOLDS; the threshold of each map is chosen on the tuning images (MSOD + MSRA-B1K) per measure.

  python -I scripts/head_outline_check.py --sod-model samba --workers 2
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

from review2 import THRESHOLDS, bscores
from review_eval import contour, dist_to, levels
from sodsam import data

VARIANTS = ("hz", "hz_nosam", "hz_noimg", "hz_nosod")


def _image(id_, sod, ds):
    G = data.load_gt(ds, id_).astype(bool)
    if not G.any():
        return None
    dG = dist_to(contour(G))
    out = {}
    for v in VARIANTS:
        p = data.OUT_ROOT / f"{sod}_{v}" / ds / "sod" / f"{id_}.png"
        if p.exists():
            x = levels(data.read_png(p))
            out[v] = {t: bscores(x >= t, G, dG) for t in THRESHOLDS}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    recs = {}
    with Pool(args.workers) as pool:
        for ds in data.TUNE_DATASETS + data.EVAL_DATASETS:
            recs[ds] = [r for r in pool.map(partial(_image, sod=args.sod_model, ds=ds), data.list_ids(ds), chunksize=8) if r]
    tune = recs[data.TUNE_DATASETS[0]] + recs[data.TUNE_DATASETS[1]]
    mean = lambda rs, v, t, k: float(np.mean([r[v][t][k] for r in rs if v in r]))
    res = {}
    for v in VARIANTS:
        if not any(v in r for r in tune):
            continue
        res[v] = {}
        for k in ("tiou5", "bf"):
            t = max(THRESHOLDS, key=lambda t: mean(tune, v, t, k))
            res[v][k] = {"thr": t, **{ds: mean(recs[ds], v, t, k) for ds in data.EVAL_DATASETS}}
        print(v, " ".join(f"{k} (t={res[v][k]['thr']}): " + " ".join(f"{res[v][k][ds]:.3f}" for ds in data.EVAL_DATASETS)
                          for k in ("tiou5", "bf")), flush=True)
    out = Path(__file__).resolve().parents[1] / "results" / "review2" / f"head_outline_{args.sod_model}.json"
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
