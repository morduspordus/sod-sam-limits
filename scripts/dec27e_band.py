"""Dec 27 (review dec27e M6): a direct test of whether F credits SAM's better outline. Samba's mask (its map at the
paper's validation threshold 231, curve index 24) is kept everywhere except in a band of width w pixels around its own
contour, where a second map decides: (sam) the mean of SAM's three probability maps with the box prompt
(samba/<ds>/sam_mask_zoom_logit_box/<id>_{1,2,3}_p.png) thresholded at tau, or, as the null without SAM, (self)
Samba's own min-max normalized map thresholded at tau, which can only move Samba's threshold near its contour. (w, tau)
are chosen per source on the 1217 validation images (MSOD, MSRA-B1K) to maximize the mean F (MSRA-B4K has no
box-prompt probability maps). On the five benchmarks: F and the boundary F-measure (3-pixel tolerance) of each output
and of Samba's mask, paired 95% bootstrap over images (2000 resamples, rng 0 per dataset), including sam - self.

  python scripts/dec24_thur_run.py scripts/dec27e_band.py --workers 8 [--smoke 30]
"""
import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy import ndimage

from sodsam import data, metrics

BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
TUNE = ["MSOD", "MSRA-B1K"]
THR_IDX = 24                     # Samba's validation threshold 231 (paper), index into metrics.f_curve
WS = [1, 2, 3, 4, 6, 8, 12, 16]
TAUS = [round(0.30 + 0.05 * i, 2) for i in range(13)]       # .30 .. .90
CFG = [(w, t) for w in WS for t in TAUS]
SRC = ["sam", "self"]


def f_of(mask, gt):
    return float(metrics.f_curve(mask.astype(np.uint8) * 255, gt)[128])


def bf(mask, gt, tol=3):
    mb = mask & ~ndimage.binary_erosion(mask)
    gb = gt & ~ndimage.binary_erosion(gt)
    if not mb.any() or not gb.any():
        return float(mb.any() == gb.any())
    dg = ndimage.distance_transform_edt(~gb)
    dm = ndimage.distance_transform_edt(~mb)
    p = float((dg[mb] <= tol).mean())
    r = float((dm[gb] <= tol).mean())
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def _prep(ds, id_):
    gt = data.load_gt(ds, id_)
    raw = data.read_png(data.run_dir("samba", ds, "sod") / f"{id_}.png")
    x = (metrics._minmax(raw) * 255).astype(np.uint8)
    S = x >= 255 - THR_IDX
    d = np.where(S, ndimage.distance_transform_edt(S), ndimage.distance_transform_edt(~S))
    pdir = data.run_dir("samba", ds, "sam_mask_zoom_logit_box")
    P = np.mean([data.read_png(pdir / f"{id_}_{k}_p.png").astype(np.float64) / 255 for k in (1, 2, 3)], 0)
    assert S.shape == P.shape == gt.shape, (ds, id_, S.shape, P.shape, gt.shape)
    return gt, raw, S, d, {"sam": P, "self": x.astype(np.float64) / 255}


def out(S, d, Q, w, tau):
    o = S.copy()
    band = d <= w
    o[band] = Q[band] >= tau
    return o


def _grid(id_, ds):
    gt, raw, S, d, Q = _prep(ds, id_)
    return np.array([f_of(S, gt)] + [f_of(out(S, d, Q[s], w, t), gt) for s in SRC for w, t in CFG])


def _eval(id_, ds, cfg):
    gt, raw, S, d, Q = _prep(ds, id_)
    fs = f_of(S, gt)
    ref = float(metrics.f_curve(raw, gt)[THR_IDX])
    assert abs(fs - ref) < 1e-12, (ds, id_, fs, ref)       # Samba's mask scores the paper's Samba F
    row = [fs, bf(S, gt)]
    for s in SRC:
        o = out(S, d, Q[s], *cfg[s])
        row += [f_of(o, gt), bf(o, gt)]
    return np.array(row)                                    # F, BF for samba, sam, self


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--out", default="results/dec27e/band.json")
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    lim = (lambda ids: ids[:args.smoke]) if args.smoke else (lambda ids: ids)
    res = {"b": args.b, "smoke": args.smoke, "ws": WS, "taus": TAUS, "datasets": {}, "tune": {}}
    with Pool(args.workers) as pool:
        G = np.concatenate([np.stack(pool.map(partial(_grid, ds=ds), lim(data.list_ids(ds)), chunksize=8))
                            for ds in TUNE])
        mean = G.mean(0)
        cfg = {}
        for j, s in enumerate(SRC):
            block = mean[1 + j * len(CFG): 1 + (j + 1) * len(CFG)]
            k = int(np.argmax(block))
            cfg[s] = CFG[k]
            res["tune"][s] = {"samba_mask": float(mean[0]), "best": float(block[k]), "w": CFG[k][0],
                              "tau": CFG[k][1]}
        print("tuning:", res["tune"], flush=True)
        for ds in BENCH:
            ids = lim(data.list_ids(ds))
            n = len(ids)
            E = np.stack(pool.map(partial(_eval, ds=ds, cfg=cfg), ids, chunksize=8))   # n x 6
            rng = np.random.default_rng(0)
            W = np.stack([np.bincount(rng.integers(0, n, size=n), minlength=n) / n for _ in range(args.b)])
            rec = {"n": n}
            col = {("F", "samba"): 0, ("BF", "samba"): 1, ("F", "sam"): 2, ("BF", "sam"): 3, ("F", "self"): 4,
                   ("BF", "self"): 5}
            for m in ("F", "BF"):
                rec[m] = {"samba": float(E[:, col[(m, "samba")]].mean())}
                for a, b in (("sam", "samba"), ("self", "samba"), ("sam", "self")):
                    xa, xb = E[:, col[(m, a)]], E[:, col[(m, b)]]
                    diff = W @ xa - W @ xb
                    lo, hi = np.percentile(diff, [2.5, 97.5])
                    rec[m][f"{a}-{b}"] = {"mean": float(xa.mean() - xb.mean()), "ci": [float(lo), float(hi)]}
            res["datasets"][ds] = rec
            print(ds, " | ".join(f"{m} {k} {v['mean']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]"
                                 for m in ("F", "BF") for k, v in rec[m].items() if k != "samba"), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("BAND_DONE", flush=True)


if __name__ == "__main__":
    main()
