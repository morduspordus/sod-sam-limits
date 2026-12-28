"""Dec 27 (review dec27e M5): a SAM-free baseline for the second protocol. Samba's two half-DUTS-TR models (folds A and
B, epoch 50, ~/samba/preds_oof/fold{A,B}/<ds>/Mamba, the models behind the out-of-fold maps) averaged with each other
(ensAB) and with the released Samba (ens3), scored like every rung: F at the validation threshold (each variant's own,
the index that maximizes its mean F over MSOD + MSRA-B1K pooled) and F^max, on the five benchmarks, with a paired 95%
bootstrap over images (2000 resamples, rng 0 per dataset) of each variant minus the Samba map.

Checks: the Samba map's validation threshold is the paper's (231, curve index 24), and every map of the three models
has the ground truth's shape.

  python scripts/dec24_thur_run.py scripts/dec27e_ensemble.py --workers 8 [--smoke 30]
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

BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
VAL = ["MSOD", "MSRA-B1K"]
FOLD = Path.home() / "samba" / "preds_oof"
NAMES = ["sod", "foldA", "foldB", "ensAB", "ens3"]


def _curves(id_, ds):
    gt = data.load_gt(ds, id_)
    s = data.read_png(data.run_dir("samba", ds, "sod") / f"{id_}.png").astype(np.float64)
    a = data.read_png(FOLD / "foldA" / ds / "Mamba" / f"{id_}.png").astype(np.float64)
    b = data.read_png(FOLD / "foldB" / ds / "Mamba" / f"{id_}.png").astype(np.float64)
    assert s.shape == a.shape == b.shape == gt.shape, (ds, id_, s.shape, a.shape, b.shape, gt.shape)
    outs = [s, a, b, (a + b) / 2, (s + a + b) / 3]
    return np.stack([metrics.f_curve(o, gt) for o in outs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--out", default="results/dec27e/ensemble.json")
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    lim = (lambda ids: ids[:args.smoke]) if args.smoke else (lambda ids: ids)
    res = {"b": args.b, "smoke": args.smoke, "names": NAMES, "datasets": {}}
    with Pool(args.workers) as pool:
        cv = np.concatenate([np.stack(pool.map(partial(_curves, ds=ds), lim(data.list_ids(ds)), chunksize=8))
                             for ds in VAL])
        thr = [int(np.argmax(cv[:, k].mean(0))) for k in range(len(NAMES))]
        res["thresholds"] = {n: 255 - t for n, t in zip(NAMES, thr)}
        print("validation thresholds (0..255):", res["thresholds"], flush=True)
        if not args.smoke:
            assert res["thresholds"]["sod"] == 231, res["thresholds"]
        for ds in BENCH:
            ids = lim(data.list_ids(ds))
            n = len(ids)
            C = np.stack(pool.map(partial(_curves, ds=ds), ids, chunksize=8))      # n x 5 x 256
            V = np.stack([C[:, k, thr[k]] for k in range(len(NAMES))], 1)          # n x 5
            rng = np.random.default_rng(0)
            W = [np.bincount(rng.integers(0, n, size=n), minlength=n) / n for _ in range(args.b)]
            rec = {"n": n, "ftune": {}, "fmax": {}}
            for meas in ("ftune", "fmax"):
                pt = V.mean(0) if meas == "ftune" else C.mean(0).max(-1)
                rec[meas]["means"] = {nm: float(v) for nm, v in zip(NAMES, pt)}
                bs = []
                for w in W:
                    m = w @ V if meas == "ftune" else np.tensordot(w, C, axes=(0, 0)).max(-1)
                    bs.append(m - m[0])
                bs = np.array(bs)
                for k, nm in enumerate(NAMES[1:], 1):
                    lo, hi = np.percentile(bs[:, k], [2.5, 97.5])
                    rec[meas][f"{nm}-sod"] = {"mean": float(pt[k] - pt[0]), "ci": [float(lo), float(hi)]}
            res["datasets"][ds] = rec
            print(ds, " | ".join(f"{meas} {k} {v['mean']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]"
                                 for meas in ("ftune", "fmax") for k, v in rec[meas].items() if k != "means"),
                  flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("ENSEMBLE_DONE", flush=True)


if __name__ == "__main__":
    main()
