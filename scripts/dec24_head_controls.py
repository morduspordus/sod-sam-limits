"""Dec 24 (review dec24b, major 2): the decoder's two DUTS-TR controls for the fusion head, without and with SAM's
image embedding, against the 2x2 cells of scripts/dec24_head_2x2.py. Three runs per cell.

Cells (Samba, mask_zoom prompt, 30 epochs, selection on MSOD + MSRA-B1K):
  msra / msra_emb       MSRA-B4K, released Samba maps                      samba_hz{,_s1,_s2} / samba_hz_emb_s*
  half / half_emb       MSRA-B4K, maps of the two half-DUTS-TR Samba models samba_hz_half_s* / samba_hz_half_emb_s*
  sub / sub_emb         DUTS-TR out-of-fold maps, 3950-image subset         samba_hz_oof_sub3950_s* / ..._emb_sub3950_s*
  dtr / dtr_emb         DUTS-TR out-of-fold maps, all images                samba_hz_oof_s* / samba_hz_oof_emb_s*
Bootstrap over images (2000 resamples, rng 0), each cell drawing one of its runs per resample (nested). Reported with
the mean point estimate and the nested 95% interval: the gain of each cell over the Samba map, and
  size[e]    sub - dtr       (fewer DUTS-TR images; ~0 if the number of images does not explain the DUTS-TR gain)
  maps[e]    half - msra     (the half models' maps on MSRA-B4K; ~0 if the model that made the maps does not explain it)
  dtr_vs_half[e]  dtr - half (the DUTS-TR gain left over MSRA-B4K with the half models' maps)
  sub_vs_msra[e]  sub - msra (the DUTS-TR gain at MSRA-B4K's size)
for e in (without, with) the embedding. Checks: Samba map = headroom.json (1e-9), the 12 runs of the 2x2 = stored
F^max (results/heads, results/dec23_nested_runs; 1e-6), each new run = its results/head/<tag>.json test F^max (1e-6).

  python -I scripts/dec24_head_controls.py --workers 30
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

from sodsam import data, metrics
from dec24_head_2x2 import CELLS as CELLS_2x2, stored  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CELLS = {**CELLS_2x2,
         "half": [f"samba_hz_half_s{s}" for s in range(3)],
         "half_emb": [f"samba_hz_half_emb_s{s}" for s in range(3)],
         "sub": [f"samba_hz_oof_sub3950_s{s}" for s in range(3)],
         "sub_emb": [f"samba_hz_oof_emb_sub3950_s{s}" for s in range(3)]}
SETS = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]


def _image(id_, ds, runs):
    gt = data.load_gt(ds, id_)
    return np.stack([metrics.f_curve(data.read_png(data.run_dir(r, ds, "sod") / f"{id_}.png"), gt)
                     for r in ["samba"] + runs])


def stored_new(run, ds):
    p = ROOT / "results" / "head" / f"{run}.json"
    return json.loads(p.read_text())["test"][ds]["Fmax"] if p.exists() else None


def contrasts(m):
    out = {f"gain_{c}": m[c] - m["sod"] for c in CELLS}
    for e, x in (("noemb", ""), ("emb", "_emb")):
        out[f"size_{e}"] = m["sub" + x] - m["dtr" + x]
        out[f"maps_{e}"] = m["half" + x] - m["msra" + x]
        out[f"dtr_vs_half_{e}"] = m["dtr" + x] - m["half" + x]
        out[f"sub_vs_msra_{e}"] = m["sub" + x] - m["msra" + x]
    return out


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
    off = {c: 1 + 3 * i for i, c in enumerate(CELLS)}
    res = {"cells": CELLS, "b": args.b, "datasets": {}}
    nchk = 0
    with Pool(args.workers) as pool:
        for ds in args.datasets:
            ids = data.list_ids(ds)[: args.limit or None]
            C = np.stack(pool.map(partial(_image, ds=ds, runs=runs), ids, chunksize=8))
            n = len(ids)
            F = C.mean(0).max(-1)
            if not args.limit:
                assert abs(F[0] - head[ds]["sod"]) < 1e-9, (ds, F[0])
                for k, r in enumerate(runs):
                    s = stored(r, ds)
                    if s is None:
                        s = stored_new(r, ds)
                    assert s is not None, ("no stored F^max", r, ds)
                    assert abs(F[1 + k] - s) < 1e-6, (ds, r, F[1 + k], s)
                    nchk += 1
            point = contrasts({"sod": F[0], **{c: F[o:o + 3].mean() for c, o in off.items()}})
            rng = np.random.default_rng(0)
            flat = C.reshape(n, -1)
            boot = {k: [] for k in point}
            for _ in range(args.b):
                w = np.bincount(rng.integers(0, n, size=n), minlength=n) / n
                m = (w @ flat).reshape(C.shape[1:]).max(-1)
                for k, v in contrasts({"sod": m[0], **{c: m[o + rng.integers(0, 3)] for c, o in off.items()}}).items():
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
    out = od / ("controls_smoke.json" if args.limit else "head_controls.json")
    out.write_text(json.dumps(res, indent=1))
    print(f"check ok: Samba map = headroom.json, {nchk} run F^max values = stored; wrote {out}")


if __name__ == "__main__":
    main()
