"""Dec 28 (review dec28a M2, M3): controls for SAM's outline in a band around Samba's contour, and where the vote acts.

M2. Non-SAM ways to move Samba's contour, each tuned on the validation images (MSOD + MSRA-B1K) exactly like SAM's band:
  sam      the mean of SAM's three box-prompt probability maps (sam_mask_zoom_logit_box_pr) in the band (the paper's)
  vscode, vstpp, mdsam   another SOD model's min-max normalized map in the band
  others   the mean of those three maps in the band
  morph    Samba's mask eroded or dilated by r pixels (r in -4..4, a disk), no band
Each output on the five benchmarks against Samba's mask (F at Samba's validation threshold 231), and sam minus each
control, paired 95% bootstrap over images (2000 resamples, rng 0 per dataset).

M3. Where the vote changes Samba's mask: for the vote with our prompt (gc_zoom) and with the box prompt (gc_p2), the
share of its changed pixels (vote xor Samba mask) within 4 and within 10 pixels of Samba's contour, and the share of the
pixels that SAM's band changes that the box-prompt vote also changes, in the same direction. Pooled over images.

  python scripts/dec24_thur_run.py scripts/dec28_band3.py --workers 8 [--smoke 30]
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
VAL = ["MSOD", "MSRA-B1K"]
THR_IDX = 24
WS = [1, 2, 3, 4, 6, 8, 12, 16]
TAUS = [round(0.30 + 0.05 * i, 2) for i in range(13)]
CFG = [(w, t) for w in WS for t in TAUS]
RS = [-4, -3, -2, -1, 1, 2, 3, 4]
BAND_SRC = ["sam", "vscode", "vstpp", "mdsam", "others"]
OTHER = ["vscode", "vstpp", "mdsam"]


def f_of(mask, gt):
    return float(metrics.f_curve(mask.astype(np.uint8) * 255, gt)[128])


def disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def morph(S, r):
    return ndimage.binary_dilation(S, disk(r)) if r > 0 else ndimage.binary_erosion(S, disk(-r))


def _load(ds, id_):
    gt = data.load_gt(ds, id_)
    raw = data.read_png(data.run_dir("samba", ds, "sod") / f"{id_}.png")
    x = (metrics._minmax(raw) * 255).astype(np.uint8)
    S = x >= 255 - THR_IDX
    d = np.where(S, ndimage.distance_transform_edt(S), ndimage.distance_transform_edt(~S))
    pdir = data.run_dir("samba", ds, "sam_mask_zoom_logit_box_pr")
    Q = {"sam": np.mean([data.read_png(pdir / f"{id_}_{k}_p.png").astype(np.float64) / 255 for k in (1, 2, 3)], 0)}
    for m in OTHER:
        Q[m] = metrics._minmax(data.read_png(data.run_dir(m, ds, "sod") / f"{id_}.png").astype(np.float64))
    Q["others"] = np.mean([Q[m] for m in OTHER], 0)
    for k, v in Q.items():
        assert v.shape == gt.shape, (ds, id_, k, v.shape, gt.shape)
    return gt, raw, S, d, Q


def band(S, d, Q, w, tau):
    o = S.copy()
    b = d <= w
    o[b] = Q[b] >= tau
    return o


def _grid(id_, ds):
    gt, raw, S, d, Q = _load(ds, id_)
    row = [f_of(S, gt)]
    for s in BAND_SRC:
        row += [f_of(band(S, d, Q[s], w, t), gt) for w, t in CFG]
    row += [f_of(morph(S, r), gt) for r in RS]
    return np.array(row)


def _eval(id_, ds, cfg, r):
    gt, raw, S, d, Q = _load(ds, id_)
    fs = f_of(S, gt)
    assert abs(fs - float(metrics.f_curve(raw, gt)[THR_IDX])) < 1e-12, (ds, id_)
    row = [fs] + [f_of(band(S, d, Q[s], *cfg[s]), gt) for s in BAND_SRC] + [f_of(morph(S, r), gt)]
    # M3: where the votes change Samba's mask
    B = band(S, d, Q["sam"], *cfg["sam"])
    cb = B != S
    counts = []
    for v in ("gc_zoom", "gc_p2"):
        V = data.read_png(data.run_dir("samba", ds, v) / f"{id_}.png") > 127
        cv = V != S
        counts += [cv.sum(), (cv & (d <= 4)).sum(), (cv & (d <= 10)).sum()]
        if v == "gc_p2":
            counts += [cb.sum(), (cb & cv & (V == B)).sum()]
    return np.array(row), np.array(counts, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--out", default="results/dec28/band3.json")
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    lim = (lambda ids: ids[:args.smoke]) if args.smoke else (lambda ids: ids)
    res = {"b": args.b, "smoke": args.smoke, "tune": {}, "datasets": {}}
    names = ["samba"] + BAND_SRC + ["morph"]
    with Pool(args.workers) as pool:
        G = np.concatenate([np.stack(pool.map(partial(_grid, ds=ds), lim(data.list_ids(ds)), chunksize=8))
                            for ds in VAL])
        mean = G.mean(0)
        cfg = {}
        for j, s in enumerate(BAND_SRC):
            block = mean[1 + j * len(CFG): 1 + (j + 1) * len(CFG)]
            k = int(np.argmax(block))
            cfg[s] = CFG[k]
            res["tune"][s] = {"w": CFG[k][0], "tau": CFG[k][1], "val_F": float(block[k])}
        mb = mean[1 + len(BAND_SRC) * len(CFG):]
        r = RS[int(np.argmax(mb))]
        res["tune"]["morph"] = {"r": r, "val_F": float(mb.max())}
        res["tune"]["samba_mask_val_F"] = float(mean[0])
        print("tuning:", json.dumps(res["tune"]), flush=True)
        for ds in BENCH:
            ids = lim(data.list_ids(ds))
            n = len(ids)
            out = pool.map(partial(_eval, ds=ds, cfg=cfg, r=r), ids, chunksize=8)
            E = np.stack([o[0] for o in out])
            Cn = np.stack([o[1] for o in out]).sum(0)
            rng = np.random.default_rng(0)
            W = np.stack([np.bincount(rng.integers(0, n, size=n), minlength=n) / n for _ in range(args.b)])
            rec = {"n": n, "F": {"samba": float(E[:, 0].mean())}}
            idx = {nm: i for i, nm in enumerate(names)}
            pairs = [(f"{s}-samba", s, "samba") for s in names[1:]] + [(f"sam-{s}", "sam", s) for s in names[2:]]
            for key, a, b in pairs:
                diff = W @ E[:, idx[a]] - W @ E[:, idx[b]]
                lo, hi = np.percentile(diff, [2.5, 97.5])
                rec["F"][key] = {"mean": float(E[:, idx[a]].mean() - E[:, idx[b]].mean()),
                                 "ci": [float(lo), float(hi)]}
            rec["vote_pixels"] = {
                "gc_zoom": {"within4": float(Cn[1] / max(Cn[0], 1)), "within10": float(Cn[2] / max(Cn[0], 1))},
                "gc_p2": {"within4": float(Cn[4] / max(Cn[3], 1)), "within10": float(Cn[5] / max(Cn[3], 1))},
                "band_changed_also_by_box_vote": float(Cn[7] / max(Cn[6], 1))}
            res["datasets"][ds] = rec
            print(ds, " | ".join(f"{k} {v['mean']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]"
                                 for k, v in rec["F"].items() if k != "samba"), "|", json.dumps(rec["vote_pixels"]),
                  flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("BAND3_DONE", flush=True)


if __name__ == "__main__":
    main()
