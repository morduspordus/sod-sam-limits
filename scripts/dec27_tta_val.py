"""Dec 27 (reviews dec26b item 4): the test-time mean of Samba's maps (Table S-controls) at validation thresholds.

The test-time mean is the per-pixel mean of Samba's maps of the image, the flipped image, and the image at 384 and
512 pixels, each resized to the image and rounded to 8 bits, exactly as scripts/tta_eval.py (tta_all). Its threshold
is the f_curve index that maximizes its mean F over MSOD + MSRA-B1K. Per benchmark: its gain over the Samba map, each
at its own validation threshold (the Samba map's: dec26_measures, index 24), with a paired 95% bootstrap interval
(2000 resamples, rng 0), and the same under F^max.

Checks (asserted, 1e-9): F^max of the Samba map and of the test-time mean equal --ref (results/dec9/tta_eval_samba.json).

  python -I scripts/dec27_tta_val.py --ref <tta_eval_samba.json> --workers 8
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

from sodsam import data, metrics

ROOT = Path(__file__).resolve().parents[1]
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
VAL = ["MSOD", "MSRA-B1K"]
RUNS = ["samba", "samba_tta_flip", "samba_tta_s384", "samba_tta_s512"]
SAMBA_T = 24
B = 2000


def _image(id_, ds):
    gt = data.load_gt(ds, id_)
    h, w = gt.shape
    ms = []
    for r in RUNS:
        m = data.read_png(data.run_dir(r, ds, "sod") / f"{id_}.png").astype(np.float64)
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        ms.append(m)
    tta = np.round(np.mean(ms, 0)).astype(np.uint8)
    sod = data.read_png(data.run_dir("samba", ds, "sod") / f"{id_}.png")
    return metrics.f_curve(sod, gt).astype(np.float64), metrics.f_curve(tta, gt).astype(np.float64)


def pct(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "results" / "dec27_valctrl" / "tta.json"))
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    ref = json.loads(Path(args.ref).read_text())
    out = {"datasets": {}}
    with Pool(args.workers) as pool:
        C = []
        for ds in VAL:
            C += pool.map(partial(_image, ds=ds), data.list_ids(ds), chunksize=16)
        assert len(C) == 1217
        assert int(np.argmax(np.mean([c[0] for c in C], 0))) == SAMBA_T
        t = int(np.argmax(np.mean([c[1] for c in C], 0)))
        out["threshold"] = t
        print("test-time mean validation threshold index", t, flush=True)
        for ds in BENCH:
            R = pool.map(partial(_image, ds=ds), data.list_ids(ds), chunksize=16)
            S = np.stack([r[0] for r in R])
            T = np.stack([r[1] for r in R])
            assert abs(S.mean(0).max() - ref[ds]["sod"]["Fmax"]) < 1e-9, ds
            assert abs(T.mean(0).max() - ref[ds]["tta_all"]["Fmax"]) < 1e-9, ds
            d = T[:, t] - S[:, SAMBA_T]
            n = len(d)
            rng = np.random.default_rng(0)
            b = [d[rng.integers(0, n, n)].mean() for _ in range(B)]
            out["datasets"][ds] = {"gain": float(d.mean()), "ci": pct(b),
                                   "gain_fmax": float(T.mean(0).max() - S.mean(0).max())}
            print(f"{ds} gain {d.mean():+.4f} [{pct(b)[0]:+.4f}, {pct(b)[1]:+.4f}] (Fmax "
                  f"{T.mean(0).max() - S.mean(0).max():+.4f})", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("wrote", args.out)
    print("TTAVAL_OK")


if __name__ == "__main__":
    main()
