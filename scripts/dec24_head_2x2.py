"""Dec 24 (review dec24a, major 1): the fusion head for Samba as a 2x2 of training data (MSRA-B4K with the released
maps, DUTS-TR with the out-of-fold maps) by input (without, with SAM's frozen image embedding), three runs per cell.

Per benchmark image, the F curves of the Samba map and of the 12 runs. Bootstrap over images (2000 resamples, rng 0);
in each resample every cell draws one of its runs independently (nested, as scripts/dec23_nested_runs.py). Reported,
with the point estimate from the run means and the nested 95% interval:
  gain[cell]       F^max(cell) - F^max(Samba map)
  data[input]      F^max(DUTS-TR cell) - F^max(MSRA-B4K cell), for each input
  emb[data]        F^max(with embedding) - F^max(without), for each training set
  interaction      data[with embedding] - data[without]
Checks: the Samba map reproduces results/dec18_headroom/headroom.json (1e-9); each run's F^max reproduces its stored
value where one exists (results/heads/<run>.json:test, results/dec23_nested_runs/{oof,oof_emb}.json; 1e-6).

  python -I scripts/dec24_head_2x2.py --workers 30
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
CELLS = {
    "msra": ["samba_hz", "samba_hz_s1", "samba_hz_s2"],
    "msra_emb": ["samba_hz_emb_s0", "samba_hz_emb_s1", "samba_hz_emb_s2"],
    "dtr": ["samba_hz_oof_s0", "samba_hz_oof_s1", "samba_hz_oof_s2"],
    "dtr_emb": ["samba_hz_oof_emb_s0", "samba_hz_oof_emb_s1", "samba_hz_oof_emb_s2"],
}
SETS = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]


def _image(id_, ds, runs):
    gt = data.load_gt(ds, id_)
    return np.stack([metrics.f_curve(data.read_png(data.run_dir(r, ds, "sod") / f"{id_}.png"), gt)
                     for r in ["samba"] + runs])


def stored(run, ds):
    p = ROOT / "results" / "heads" / f"{run}.json"
    if p.exists():
        t = json.loads(p.read_text()).get("test", {})
        if ds in t:
            return t[ds]["Fmax"]
    for tag in ("oof", "oof_emb"):
        p = ROOT / "results" / "dec23_nested_runs" / f"{tag}.json"
        if p.exists():
            r = json.loads(p.read_text())
            if run in r["runs"] and ds in r["datasets"]:
                return r["datasets"][ds]["Fmax"]["runs"][r["runs"].index(run)]
    return None


def contrasts(m):
    """m: dict cell -> F^max (scalar or array)."""
    return {"gain_msra": m["msra"] - m["sod"], "gain_msra_emb": m["msra_emb"] - m["sod"],
            "gain_dtr": m["dtr"] - m["sod"], "gain_dtr_emb": m["dtr_emb"] - m["sod"],
            "data_noemb": m["dtr"] - m["msra"], "data_emb": m["dtr_emb"] - m["msra_emb"],
            "emb_msra": m["msra_emb"] - m["msra"], "emb_dtr": m["dtr_emb"] - m["dtr"],
            "interaction": (m["dtr_emb"] - m["msra_emb"]) - (m["dtr"] - m["msra"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--datasets", nargs="+", default=SETS)
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N images per set, no checks")
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    head = json.loads((ROOT / "results" / "dec18_headroom" / "headroom.json").read_text())["samba"]
    runs = [r for c in CELLS.values() for r in c]
    res = {"cells": CELLS, "b": args.b, "datasets": {}}
    nchk = 0
    with Pool(args.workers) as pool:
        for ds in args.datasets:
            ids = data.list_ids(ds)
            if args.limit:
                ids = ids[:args.limit]
            C = np.stack(pool.map(partial(_image, ds=ds, runs=runs), ids, chunksize=8))   # n x 13 x 256
            n = len(ids)
            F = C.mean(0).max(-1)
            if not args.limit:
                assert abs(F[0] - head[ds]["sod"]) < 1e-9, (ds, F[0])
                for k, r in enumerate(runs):
                    s = stored(r, ds)
                    if s is not None:
                        assert abs(F[1 + k] - s) < 1e-6, (ds, r, F[1 + k], s)
                        nchk += 1
            off = {c: 1 + 3 * i for i, c in enumerate(CELLS)}
            point = contrasts({"sod": F[0], **{c: F[o:o + 3].mean() for c, o in off.items()}})
            rng = np.random.default_rng(0)
            flat = C.reshape(n, -1)
            boot = {k: [] for k in point}
            for _ in range(args.b):
                w = np.bincount(rng.integers(0, n, size=n), minlength=n) / n
                m = (w @ flat).reshape(C.shape[1:]).max(-1)
                pick = {c: m[o + rng.integers(0, 3)] for c, o in off.items()}
                for k, v in contrasts({"sod": m[0], **pick}).items():
                    boot[k].append(v)
            rec = {"n": n, "Fmax": {"sod": float(F[0]), **{c: [float(x) for x in F[o:o + 3]] for c, o in off.items()}}}
            for k, v in point.items():
                lo, hi = np.percentile(boot[k], [2.5, 97.5])
                rec[k] = {"mean": float(v), "nested95": [float(lo), float(hi)]}
            res["datasets"][ds] = rec
            print(ds, " | ".join(f"{k} {rec[k]['mean']:+.4f} [{rec[k]['nested95'][0]:+.4f}, "
                                 f"{rec[k]['nested95'][1]:+.4f}]" for k in point), flush=True)
    od = ROOT / "results" / "dec24_head_2x2"
    od.mkdir(parents=True, exist_ok=True)
    out = od / ("smoke.json" if args.limit else "head_2x2.json")
    out.write_text(json.dumps(res, indent=1))
    print(f"check ok: Samba map = headroom.json, {nchk} run F^max values = stored; wrote {out}")


if __name__ == "__main__":
    main()
