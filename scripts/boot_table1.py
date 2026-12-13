"""Significance marks for Table 1 (TPAMI W5): paired bootstrap over images of the F^max gain over the SOD map of the
vote (gc_zoom) and of the fusion head as Table 1 reports it, the mean of the F^max of its three training runs
(<sod>_hz, _hz_s1, _hz_s2). On each resample every F^max is recomputed (max of the mean F curve), so the head's gain is
mean_s F^max(run s) - F^max(SOD) on that resample. 2000 resamples, rng 0, as bootstrap_ci.py.

  python -I scripts/boot_table1.py --out results/bootstrap/table1_marks.json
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

MAPS = lambda sod: {"sod": (sod, "sod"), "vote": (sod, "gc_zoom"), "h0": (f"{sod}_hz", "sod"),
                    "h1": (f"{sod}_hz_s1", "sod"), "h2": (f"{sod}_hz_s2", "sod")}


def _curves(id_, ds, maps):
    g = data.load_gt(ds, id_)
    out = {}
    for k, (run, sub) in maps.items():
        p = data.read_png(data.run_dir(run, ds, sub) / f"{id_}.png")
        assert p.shape == g.shape, (run, ds, id_)
        out[k] = metrics.f_curve(p, g)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["selfreformer", "samba"])
    ap.add_argument("--datasets", nargs="+", default=data.EVAL_DATASETS)
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = {}
    for sod in args.models:
        maps = MAPS(sod)
        for ds in args.datasets:
            ids = data.list_ids(ds)
            with Pool(args.workers) as pool:
                cs = list(pool.imap(partial(_curves, ds=ds, maps=maps), ids, chunksize=8))
            C = {k: np.stack([c[k] for c in cs]).astype(np.float64) for k in maps}
            F = {k: float(C[k].mean(0).max()) for k in maps}
            rng = np.random.default_rng(0)
            idx = rng.integers(0, len(ids), size=(args.b, len(ids)))
            B = {k: np.array([C[k][i].mean(0).max() for i in idx]) for k in maps}
            dv = B["vote"] - B["sod"]
            dh = (B["h0"] + B["h1"] + B["h2"]) / 3 - B["sod"]
            R = {"n": len(ids), "Fmax": F,
                 "vote-sod": {"diff": F["vote"] - F["sod"], "ci": [float(np.percentile(dv, 2.5)), float(np.percentile(dv, 97.5))]},
                 "headmean-sod": {"diff": (F["h0"] + F["h1"] + F["h2"]) / 3 - F["sod"],
                                  "ci": [float(np.percentile(dh, 2.5)), float(np.percentile(dh, 97.5))]}}
            res.setdefault(sod, {})[ds] = R
            print(sod, ds, {k: round(v, 4) for k, v in F.items()}, "vote", [round(x, 4) for x in R["vote-sod"]["ci"]],
                  "head mean", round(R["headmean-sod"]["diff"], 4), [round(x, 4) for x in R["headmean-sod"]["ci"]], flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
