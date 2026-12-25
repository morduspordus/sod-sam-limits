"""Dec 24 (review dec24e M1): does the DUTS-TR head need SAM's masks, or do any image-specific regions do?

Cells (Samba, 30 epochs, out-of-fold DUTS-TR maps, selection on MSOD + MSRA-B1K), runs per cell as available:
  dtr       SAM's masks and probabilities (mask_zoom)                     samba_hz_oof_s*
  dtr_emb   the same with SAM's image embedding                           samba_hz_oof_emb_s*
  colreg    the colour-region stand-ins (scripts/dec24_colreg.py)          samba_hz_oof_colreg_s*
Bootstrap over images (2000 resamples, rng 0), each cell drawing one of its runs per resample (nested, as
scripts/dec24_head_controls.py). Reported with the run-mean point estimate and the nested 95% interval: each cell's
gain over the Samba map, dtr - colreg, and dtr_emb - colreg. Checks: the Samba map = headroom.json (1e-9); every run's
F^max = its stored value (results/heads, results/dec23_nested_runs, results/head/<tag>.json; 1e-6).

  python -I scripts/dec24_colreg_eval.py --workers 30 [--runs 3|5]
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

from dec24_head_2x2 import stored  # noqa: E402
from dec24_head_controls import _image, stored_new  # noqa: E402
from sodsam import data, metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SETS = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]


def contrasts(m):
    return {"gain_dtr": m["dtr"] - m["sod"], "gain_dtr_emb": m["dtr_emb"] - m["sod"], "gain_colreg": m["colreg"] - m["sod"],
            "dtr_minus_colreg": m["dtr"] - m["colreg"], "dtr_emb_minus_colreg": m["dtr_emb"] - m["colreg"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--runs", type=int, default=3, help="runs per cell (3, or 5 with seeds 3-4)")
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    cells = {"dtr": [f"samba_hz_oof_s{s}" for s in range(args.runs)],
             "dtr_emb": [f"samba_hz_oof_emb_s{s}" for s in range(args.runs)],
             "colreg": [f"samba_hz_oof_colreg_s{s}" for s in range(args.runs)]}
    head = json.loads((ROOT / "results" / "dec18_headroom" / "headroom.json").read_text())["samba"]
    runs = [r for c in cells.values() for r in c]
    off, o = {}, 1
    for c, rs in cells.items():
        off[c] = (o, len(rs))
        o += len(rs)
    res = {"cells": cells, "b": args.b, "datasets": {}}
    nchk = 0
    with Pool(args.workers) as pool:
        for ds in SETS:
            ids = data.list_ids(ds)
            C = np.stack(pool.map(partial(_image, ds=ds, runs=runs), ids, chunksize=8))
            n = len(ids)
            F = C.mean(0).max(-1)
            assert abs(F[0] - head[ds]["sod"]) < 1e-9, (ds, F[0])
            for k, r in enumerate(runs):
                s = stored(r, ds)
                if s is None:
                    s = stored_new(r, ds)
                assert s is not None, ("no stored F^max", r, ds)
                assert abs(F[1 + k] - s) < 1e-6, (ds, r, F[1 + k], s)
                nchk += 1
            point = contrasts({"sod": F[0], **{c: F[a:a + k].mean() for c, (a, k) in off.items()}})
            rng = np.random.default_rng(0)
            flat = C.reshape(n, -1)
            boot = {k: [] for k in point}
            for _ in range(args.b):
                w = np.bincount(rng.integers(0, n, size=n), minlength=n) / n
                m = (w @ flat).reshape(C.shape[1:]).max(-1)
                for k, v in contrasts({"sod": m[0], **{c: m[a + rng.integers(0, kk)] for c, (a, kk) in off.items()}}).items():
                    boot[k].append(v)
            rec = {"n": n, "Fmax": {"sod": float(F[0]), **{c: [float(x) for x in F[a:a + k]] for c, (a, k) in off.items()}}}
            for k, v in point.items():
                lo, hi = np.percentile(boot[k], [2.5, 97.5])
                rec[k] = {"mean": float(v), "nested95": [float(lo), float(hi)]}
            res["datasets"][ds] = rec
            print(ds, " | ".join(f"{k} {rec[k]['mean']:+.4f} [{rec[k]['nested95'][0]:+.4f}, "
                                 f"{rec[k]['nested95'][1]:+.4f}]" for k in point), flush=True)
    od = ROOT / "results" / "dec24_colreg"
    od.mkdir(parents=True, exist_ok=True)
    out = od / f"colreg_eval_r{args.runs}.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"check ok: Samba map = headroom.json, {nchk} run F^max values = stored; wrote {out}")


if __name__ == "__main__":
    main()
