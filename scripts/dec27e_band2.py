"""Dec 28 (follow-up of review dec27e M6, scripts/dec27e_band.py): is the gain of SAM's outline in a band around the
SOD mask robust? For each SOD model (Samba, SelfReformer) and prompt (box: sam_mask_zoom_logit_box_pr, ours:
sam_mask_zoom), the SOD mask at its own validation threshold is kept except within w pixels of its contour, where the
mean of SAM's three probability maps thresholded at tau decides. (w, tau) are chosen per model and prompt on the
validation images (MSOD + MSRA-B1K) to maximize the mean F, and the tuning surface is stored. Scored on the five
benchmarks and, for Samba, the three held-out sets: F of the band output minus the SOD mask, paired 95% bootstrap over
images (2000 resamples, rng 0 per dataset). For Samba, the band is also applied on top of the vote (gc_zoom with our
prompt, gc_p2 with the box prompt), around the vote's contour, with the (w, tau) tuned above (not retuned): vote+band
minus the SOD mask and minus the vote.

Checks: Samba's validation threshold is the paper's (231) and SelfReformer's 199, and each SOD mask scores the F curve
of its map at that threshold, image by image.

  python scripts/dec24_thur_run.py scripts/dec27e_band2.py --workers 8 [--smoke 30]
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
HELD = ["HRSOD-TE-1k", "UHRSD-TE-1k", "THUR15K"]
VAL = ["MSOD", "MSRA-B1K"]
WS = [1, 2, 3, 4, 6, 8, 12, 16]
TAUS = [round(0.30 + 0.05 * i, 2) for i in range(13)]
CFG = [(w, t) for w in WS for t in TAUS]
PROMPT = {"box": {"samba": "sam_mask_zoom_logit_box_pr", "selfreformer": "sam_mask_zoom_logit_box"},
          "ours": {"samba": "sam_mask_zoom", "selfreformer": "sam_mask_zoom"}}
VOTE = {"ours": "gc_zoom", "box": "gc_p2"}
EXPECT_THR = {"samba": 231, "selfreformer": 199}


def f_of(mask, gt):
    return float(metrics.f_curve(mask.astype(np.uint8) * 255, gt)[128])


def dist_to_contour(M):
    return np.where(M, ndimage.distance_transform_edt(M), ndimage.distance_transform_edt(~M))


def band(M, d, P, w, tau):
    o = M.copy()
    b = d <= w
    o[b] = P[b] >= tau
    return o


def _load(ds, id_, model, prompt, thr_idx):
    gt = data.load_gt(ds, id_)
    raw = data.read_png(data.run_dir(model, ds, "sod") / f"{id_}.png")
    x = (metrics._minmax(raw) * 255).astype(np.uint8)
    S = x >= 255 - thr_idx
    pdir = data.run_dir(model, ds, PROMPT[prompt][model])
    P = np.mean([data.read_png(pdir / f"{id_}_{k}_p.png").astype(np.float64) / 255 for k in (1, 2, 3)], 0)
    assert S.shape == P.shape == gt.shape, (ds, id_, model, prompt, S.shape, P.shape, gt.shape)
    return gt, raw, S, P


def _curve(id_, ds, model):
    gt = data.load_gt(ds, id_)
    return metrics.f_curve(data.read_png(data.run_dir(model, ds, "sod") / f"{id_}.png"), gt)


def _grid(id_, ds, model, prompt, thr_idx):
    gt, raw, S, P = _load(ds, id_, model, prompt, thr_idx)
    d = dist_to_contour(S)
    return np.array([f_of(S, gt)] + [f_of(band(S, d, P, w, t), gt) for w, t in CFG])


def _eval(id_, ds, model, prompt, thr_idx, w, tau, with_vote):
    gt, raw, S, P = _load(ds, id_, model, prompt, thr_idx)
    fs = f_of(S, gt)
    ref = float(metrics.f_curve(raw, gt)[thr_idx])
    assert abs(fs - ref) < 1e-12, (ds, id_, fs, ref)
    row = [fs, f_of(band(S, dist_to_contour(S), P, w, tau), gt)]
    if with_vote:
        V = data.read_png(data.run_dir(model, ds, VOTE[prompt]) / f"{id_}.png") > 127
        assert V.shape == gt.shape
        row += [f_of(V, gt), f_of(band(V, dist_to_contour(V), P, w, tau), gt)]
    return np.array(row)


def boot(E, pairs, b, n):
    rng = np.random.default_rng(0)
    W = np.stack([np.bincount(rng.integers(0, n, size=n), minlength=n) / n for _ in range(b)])
    out = {}
    for name, a, c in pairs:
        diff = W @ E[:, a] - W @ E[:, c]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        out[name] = {"mean": float(E[:, a].mean() - E[:, c].mean()), "ci": [float(lo), float(hi)]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--out", default="results/dec27e/band2.json")
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    lim = (lambda ids: ids[:args.smoke]) if args.smoke else (lambda ids: ids)
    res = {"b": args.b, "smoke": args.smoke, "ws": WS, "taus": TAUS, "runs": {}}
    with Pool(args.workers) as pool:
        for model in ("samba", "selfreformer"):
            cv = np.concatenate([np.stack(pool.map(partial(_curve, ds=ds, model=model), lim(data.list_ids(ds)),
                                                   chunksize=16)) for ds in VAL])
            thr_idx = int(np.argmax(cv.mean(0)))
            print(model, "validation threshold", 255 - thr_idx, flush=True)
            if not args.smoke:
                assert 255 - thr_idx == EXPECT_THR[model], (model, 255 - thr_idx)
            for prompt in ("box", "ours"):
                key = f"{model}_{prompt}"
                G = np.concatenate([np.stack(pool.map(partial(_grid, ds=ds, model=model, prompt=prompt,
                                                              thr_idx=thr_idx), lim(data.list_ids(ds)), chunksize=8))
                                    for ds in VAL])
                mean = G.mean(0)
                k = int(np.argmax(mean[1:]))
                w, tau = CFG[k]
                rec = {"thr": 255 - thr_idx, "tune_mask": float(mean[0]), "tune_best": float(mean[1 + k]),
                       "w": w, "tau": tau, "surface": {f"{a}_{b}": float(m) for (a, b), m in zip(CFG, mean[1:])},
                       "datasets": {}}
                print(key, "tuned w", w, "tau", tau, f"val F {mean[0]:.4f} -> {mean[1 + k]:.4f}", flush=True)
                sets = BENCH + (HELD if model == "samba" else [])
                for ds in sets:
                    ids = lim(data.list_ids(ds))
                    wv = model == "samba"
                    E = np.stack(pool.map(partial(_eval, ds=ds, model=model, prompt=prompt, thr_idx=thr_idx, w=w,
                                                  tau=tau, with_vote=wv), ids, chunksize=8))
                    pairs = [("band-sod", 1, 0)]
                    if wv:
                        pairs += [("vote-sod", 2, 0), ("voteband-sod", 3, 0), ("voteband-vote", 3, 2)]
                    rec["datasets"][ds] = {"n": len(ids), "sod": float(E[:, 0].mean()),
                                           **boot(E, pairs, args.b, len(ids))}
                    print(key, ds, " | ".join(f"{p} {v['mean']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]"
                                              for p, v in rec["datasets"][ds].items() if isinstance(v, dict)),
                          flush=True)
                res["runs"][key] = rec
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                Path(args.out).write_text(json.dumps(res, indent=1))
    print("BAND2_DONE", flush=True)


if __name__ == "__main__":
    main()
