"""Dec 17 (CVIU reviews, 8-bit saturation): checks of Samba's float maps (scripts/samba_float_pred.py) and their saturation.

Per dataset (data.list_ids, the paper's images) and image:
  * reproduction: R = the float map m rounded as cv2.imwrite rounds (np.rint, half to even, clipped to 0..255),
    compared with (a) the paper's stored map output/samba/<ds>/sod/<id>.png (the vote's and SAM's input), (b) the PNG
    written by the rerun (<root>/png/<samba ds>/<id>.png), and the rerun PNG with the stored map: fraction of identical
    pixels (pooled), images with any difference, max abs difference.
  * saturation of the 8-bit map (s8 = map / max, the vote's normalization): share of pixels at the vote's clip levels
    (s8 <= 1/255 or s8 >= 254/255), of pixels at exactly 0 or 255, and, as in the supplement (dec12b_stats.py), the
    share of the mask's pixels (s8 >= 1/2) with s8 >= 254/255.
  * saturation of the float map (sf = m / max m): share with sf < 1/255 or sf > 254/255, and with sf < eps or
    sf > 1 - eps (eps = 1e-6: still clipped by the float vote); the mask share as above.
  * logits: Samba's raw logits z (448 x 448) at the pixels where its min-max normalized sigmoid is below 1/255 or above
    254/255 (histograms, quantiles); and the float vote's L = logit(clip(sf, eps)) at the 8-bit clip pixels.
Mean per-image shares and pooled histograms per dataset go to <out json>.

  python -I scripts/dec17_float_check.py --root ~/sodsam/output/samba_float --workers 16 --out results/dec17_float/check.json
"""
import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

from sodsam import data

EDGES = np.arange(-60.0, 60.0 + 1e-9, 0.25)          # logit histogram bins; under/overflow in the end bins
SAMBA_DS = {"MSRA-B1K": "MSRA-B", "MSRA-B4K": "MSRA-B"}
EPS = 1e-6


def hist(v):
    return np.histogram(np.clip(v, EDGES[0], EDGES[-1]), EDGES)[0].astype(np.int64)


def _image(id_, ds, root):
    stored = data.read_png(data.run_dir("samba", ds, "sod") / f"{id_}.png").astype(np.int64)
    with np.load(Path(root) / ds / f"{id_}.npz") as f:
        m, z, smin, smax = f["m"], f["z"].astype(np.float64), float(f["smin"]), float(f["smax"])
    new = data.read_png(Path(root) / "png" / SAMBA_DS.get(ds, ds) / f"{id_}.png").astype(np.int64)
    resized = m.shape != stored.shape
    if resized:      # as the paper's import (sod_models.Precomputed) and pipeline.load_sod_float
        m = cv2.resize(m.astype(np.float32), (stored.shape[1], stored.shape[0]), interpolation=cv2.INTER_LINEAR)
        new = cv2.resize(new.astype(np.uint8), (stored.shape[1], stored.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.int64)
    R = np.clip(np.rint(m.astype(np.float64)), 0, 255).astype(np.int64)
    rec = {"npx": stored.size, "resized": resized}
    for k, (a, b) in {"round_vs_stored": (R, stored), "round_vs_rerun": (R, new), "rerun_vs_stored": (new, stored)}.items():
        d = np.abs(a - b)
        rec[k] = (int((d == 0).sum()), int(d.max()))
    s8 = stored / max(stored.max(), 1)
    sf = m.astype(np.float64) / (m.max() + 1e-13)
    mask8 = s8 >= 0.5
    clip8 = (s8 <= 1 / 255) | (s8 >= 254 / 255)
    rec["sat8"] = float(clip8.mean())
    rec["sat8_lo"], rec["sat8_hi"] = float((s8 <= 1 / 255).mean()), float((s8 >= 254 / 255).mean())
    rec["sat8_strict"] = float(((stored == 0) | (stored == 255)).mean())
    rec["mask8"], rec["mask8_clip"] = int(mask8.sum()), int((mask8 & (s8 >= 254 / 255)).sum())
    rec["satf"] = float(((sf < 1 / 255) | (sf > 254 / 255)).mean())
    rec["satf_lo"], rec["satf_hi"] = float((sf < 1 / 255).mean()), float((sf > 254 / 255).mean())
    rec["satf_eps"] = float(((sf < EPS) | (sf > 1 - EPS)).mean())
    maskf = sf >= 0.5
    rec["maskf"], rec["maskf_clip"] = int(maskf.sum()), int((maskf & (sf > 254 / 255)).sum())
    L = np.log(np.clip(sf, EPS, 1 - EPS) / (1 - np.clip(sf, EPS, 1 - EPS)))
    rec["hL_clip8_lo"], rec["hL_clip8_hi"] = hist(L[s8 <= 1 / 255]), hist(L[s8 >= 254 / 255])
    # raw logits at 448: where the min-max normalized sigmoid is saturated
    sig = 1 / (1 + np.exp(-z))
    q = (sig - smin) / max(smax - smin, 1e-30)
    rec["hz_all"], rec["hz_lo"], rec["hz_hi"] = hist(z), hist(z[q < 1 / 255]), hist(z[q > 254 / 255])
    rec["z448_lo"], rec["z448_hi"] = float((q < 1 / 255).mean()), float((q > 254 / 255).mean())
    rec["zmin"], rec["zmax"] = float(z.min()), float(z.max())
    return rec


def quantiles(h, qs=(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)):
    c = np.cumsum(h)
    if c[-1] == 0:
        return None
    mids = (EDGES[:-1] + EDGES[1:]) / 2
    return {str(q): float(mids[np.searchsorted(c, q * c[-1])]) for q in qs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--datasets", nargs="+", default=data.TUNE_DATASETS_ALL + data.EVAL_DATASETS + ["SOC-Val"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = {"eps": EPS, "edges": [float(EDGES[0]), float(EDGES[-1]), 0.25], "datasets": {}}
    with Pool(args.workers) as pool:
        for ds in args.datasets:
            ids = data.list_ids(ds)
            R = pool.map(partial(_image, ds=ds, root=args.root), ids, chunksize=16)
            npx = sum(r["npx"] for r in R)
            d = {"n": len(ids), "resized": sum(r["resized"] for r in R), "pixels": npx}
            for k in ("round_vs_stored", "round_vs_rerun", "rerun_vs_stored"):
                d[k] = {"frac_identical": sum(r[k][0] for r in R) / npx,
                        "images_differing": sum(r[k][0] < r["npx"] for r in R),
                        "max_abs_diff": max(r[k][1] for r in R)}
            for k in ("sat8", "sat8_lo", "sat8_hi", "sat8_strict", "satf", "satf_lo", "satf_hi", "satf_eps",
                      "z448_lo", "z448_hi"):
                d[k] = float(np.mean([r[k] for r in R]))
            d["mask8_clip_share"] = sum(r["mask8_clip"] for r in R) / max(sum(r["mask8"] for r in R), 1)
            d["maskf_clip_share"] = sum(r["maskf_clip"] for r in R) / max(sum(r["maskf"] for r in R), 1)
            d["zmin_median"], d["zmax_median"] = float(np.median([r["zmin"] for r in R])), float(np.median([r["zmax"] for r in R]))
            for k in ("hL_clip8_lo", "hL_clip8_hi", "hz_all", "hz_lo", "hz_hi"):
                h = np.sum([r[k] for r in R], axis=0)
                d[k] = {"hist": h.tolist(), "quantiles": quantiles(h)}
            res["datasets"][ds] = d
            print(f"{ds:10s} n={d['n']} resized={d['resized']} | round vs stored: identical "
                  f"{d['round_vs_stored']['frac_identical']:.6f}, images differing {d['round_vs_stored']['images_differing']}, "
                  f"max diff {d['round_vs_stored']['max_abs_diff']} | round vs rerun png: "
                  f"{d['round_vs_rerun']['frac_identical']:.6f} (max {d['round_vs_rerun']['max_abs_diff']}) | rerun vs stored: "
                  f"{d['rerun_vs_stored']['frac_identical']:.6f} (max {d['rerun_vs_stored']['max_abs_diff']})", flush=True)
            print(f"{'':10s} 8-bit at clip levels {d['sat8']:.3f} (lo {d['sat8_lo']:.3f} hi {d['sat8_hi']:.3f}; exactly 0/255 "
                  f"{d['sat8_strict']:.3f}; mask share {d['mask8_clip_share']:.3f}) | float <1/255 or >254/255 {d['satf']:.3f} "
                  f"(lo {d['satf_lo']:.3f} hi {d['satf_hi']:.3f}; mask share {d['maskf_clip_share']:.3f}); at eps {EPS:g}: "
                  f"{d['satf_eps']:.3f}", flush=True)
            print(f"{'':10s} raw logits at 448: median per-image min {d['zmin_median']:.1f} max {d['zmax_median']:.1f}; "
                  f"z where saturated low {d['hz_lo']['quantiles']}; high {d['hz_hi']['quantiles']}", flush=True)
            print(f"{'':10s} float vote L at 8-bit clip pixels: low {d['hL_clip8_lo']['quantiles']}; high "
                  f"{d['hL_clip8_hi']['quantiles']}", flush=True)
    checks = []
    for ds, d in res["datasets"].items():
        assert d["round_vs_rerun"]["max_abs_diff"] <= 1, (ds, "rounding the float map does not give the rerun PNG")
        checks.append(f"{ds}: n={d['n']} round_vs_rerun identical {d['round_vs_rerun']['frac_identical']:.6f} "
                      f"round_vs_stored identical {d['round_vs_stored']['frac_identical']:.6f}")
    res["checks"] = checks
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res))
    print("CHECKS:\n" + "\n".join(checks), flush=True)
    print("FLOATCHECK_DONE", flush=True)


if __name__ == "__main__":
    main()
