"""Dec 22 (CVIU review concern 2): how much of what SAM's masks offer can a vote reach that, with the SOD model's
parameters, mostly removes pixels from the SOD mask?

Per SOD model and benchmark (paper's prompt mask_zoom, stored maps):
  S*   the SOD map binarized at its benchmark F^max threshold (metrics.f_curve: index i <-> uint8(minmax * 255) >= 255 - i)
  oracle_all  per image the best of the SOD map's curve and SAM's three masks (exactly scripts/dec18_headroom.py)
  oracle_in   the same, but only with the SAM masks that lie inside S* (at least 95% of the mask's pixels in S*)
  reach       (oracle_in - sod) / (oracle_all - sod): the share of the oracle's gain open to a removal-only rule
  vote_out    the vote's pixels outside S*, pooled over the benchmark, as a share of its pixels; and the share of
              images where the vote adds outside S* more than 1% of the area of S*
Check (asserted, 1e-9): sod, vote and oracle_all reproduce results/dec18_headroom/headroom.json.

  python -I scripts/dec22_reach.py --models samba selfreformer --workers 12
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
INSIDE = 0.95


def _load(id_, m, ds):
    gt = data.load_gt(ds, id_)
    sod = data.read_png(data.run_dir(m, ds, "sod") / f"{id_}.png")
    d = data.run_dir(m, ds, "sam_mask_zoom")
    sams = [data.read_png(d / f"{id_}_{k}.png") > 0 for k in (1, 2, 3)]
    vote = data.read_png(data.run_dir(m, ds, "gc_zoom") / f"{id_}.png") > 0
    return gt, sod, sams, vote


def _sod_curve(id_, m, ds):
    gt, sod, _, _ = _load(id_, m, ds)
    return metrics.f_curve(sod, gt)


def _image(id_, m, ds, thr):
    gt, sod, sams, vote = _load(id_, m, ds)
    x = (metrics._minmax(sod) * 255).astype(np.uint8)
    s_star = x >= thr
    c_sod = metrics.f_curve(sod, gt)
    c_sam = [metrics.f_curve(k.astype(np.uint8) * 255, gt) for k in sams]
    cs = [c_sod] + c_sam
    best_all = cs[int(np.argmax([c.max() for c in cs]))]
    inside = [k.sum() > 0 and (k & s_star).sum() >= INSIDE * k.sum() for k in sams]
    cs_in = [c_sod] + [c for c, ok in zip(c_sam, inside) if ok]
    best_in = cs_in[int(np.argmax([c.max() for c in cs_in]))]
    out_px = int((vote & ~s_star).sum())
    return (c_sod, best_all, best_in, metrics.f_curve(vote.astype(np.uint8) * 255, gt), out_px, int(vote.sum()),
            out_px > 0.01 * max(int(s_star.sum()), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["samba", "selfreformer"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    H = json.loads((ROOT / "results" / "dec18_headroom" / "headroom.json").read_text())
    res = {}
    with Pool(args.workers) as pool:
        for m in args.models:
            res[m] = {}
            for ds in data.EVAL_DATASETS:
                ids = data.list_ids(ds)
                sod_mean = np.mean(pool.map(partial(_sod_curve, m=m, ds=ds), ids, chunksize=16), axis=0)
                thr = 255 - int(np.argmax(sod_mean))
                R = pool.map(partial(_image, m=m, ds=ds, thr=thr), ids, chunksize=16)
                f = {k: float(np.mean([r[j] for r in R], axis=0).max()) for j, k in
                     enumerate(("sod", "oracle_all", "oracle_in", "vote"))}
                h = H[m][ds]
                for k in ("sod", "oracle_all", "vote"):
                    assert abs(f[k] - h[k]) < 1e-9, (m, ds, k, f[k], h[k])
                rec = dict(f, n=len(ids), threshold=thr,
                           reach=(f["oracle_in"] - f["sod"]) / (f["oracle_all"] - f["sod"]),
                           vote_out_px_share=float(sum(r[4] for r in R) / max(sum(r[5] for r in R), 1)),
                           vote_adds_images=float(np.mean([r[6] for r in R])))
                res[m][ds] = rec
                print(f"{m} {ds} thr {thr} sod {f['sod']:.4f} oracle {f['oracle_all']:.4f} oracle_in "
                      f"{f['oracle_in']:.4f} reach {rec['reach']:.1%} | vote px outside S* {rec['vote_out_px_share']:.2%}, "
                      f"images adding >1% {rec['vote_adds_images']:.1%}", flush=True)
    print("check ok: sod, vote, oracle_all = headroom.json")
    od = ROOT / "results" / "dec22_reach"
    od.mkdir(parents=True, exist_ok=True)
    (od / "reach.json").write_text(json.dumps(res, indent=1))
    print("wrote", od / "reach.json")


if __name__ == "__main__":
    main()
