"""Dec 17 (CVIU reviews, 8-bit saturation): per SOD model and benchmark, how saturated its stored 8-bit map is at the
vote's clip levels, next to the map's F^max (for the analysis of the vote's gain, scripts/dec17_sat_analysis.py).

Models: name=run:<sod model> (output/<sod model>/<ds>/sod/<id>.png, the vote's input) or name=png:<root>
(<root>/<ds>/<id>.png, e.g. Samba checkpoint maps of samba_float_pred.py --no-float, resized to the image size with
bilinear interpolation when it differs, as sod_models.Precomputed imports a map).
Per image, with s = map / max (the vote's normalization, fusion2.prepare):
  sat        share of pixels at the vote's clip levels, s <= 1/255 or s >= 254/255 (lo / hi parts too)
  sat_strict share of pixels at exactly 0 or 255
  satwrong   share of pixels at a clip level on the wrong side of the GT (s >= 254/255 on background, s <= 1/255 on
             the object): confidently wrong pixels
  nll        mean log loss of s clipped to [1/255, 254/255] against the GT
and the F curve (metrics.f_curve, all images) for the map's F^max. Means over images per benchmark.

  python -I scripts/dec17_sat_stats.py --models samba=run:samba ep2=png:<root> --out results/dec17_float/sat_stats.json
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

KEYS = ("sat", "sat_lo", "sat_hi", "sat_strict", "satwrong", "nll")


def _load(spec, ds, id_, shape):
    kind, src = spec.split(":", 1)
    if kind == "run":
        return data.read_png(data.run_dir(src, ds, "sod") / f"{id_}.png")
    a = cv2.imread(str(Path(src) / ds / f"{id_}.png"), cv2.IMREAD_GRAYSCALE)
    if a is None:
        raise FileNotFoundError(Path(src) / ds / f"{id_}.png")
    if a.shape != shape:
        a = cv2.resize(a, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return a


def _image(id_, ds, specs):
    gt = data.load_gt(ds, id_).astype(bool)
    img_shape = data.load_image(ds, id_).shape[:2]
    out = []
    for spec in specs:
        m = _load(spec, ds, id_, img_shape)
        s = m / max(int(m.max()), 1)
        lo, hi = s <= 1 / 255, s >= 254 / 255
        sc = np.clip(s, 1 / 255, 254 / 255)
        r = {"sat": float((lo | hi).mean()), "sat_lo": float(lo.mean()), "sat_hi": float(hi.mean()),
             "sat_strict": float(((m == 0) | (m == 255)).mean()), "satwrong": float(((hi & ~gt) | (lo & gt)).mean()),
             "nll": float(-np.where(gt, np.log(sc), np.log(1 - sc)).mean())}
        out.append((r, metrics.f_curve(m, gt)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name=run:<sod model> | name=png:<root>")
    ap.add_argument("--datasets", nargs="+", default=data.EVAL_DATASETS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    names = [m.split("=", 1)[0] for m in args.models]
    specs = [m.split("=", 1)[1] for m in args.models]
    res = {"models": dict(zip(names, specs)), "datasets": {}}
    with Pool(args.workers) as pool:
        for ds in args.datasets:
            ids = data.list_ids(ds)
            R = pool.map(partial(_image, ds=ds, specs=specs), ids, chunksize=16)
            res["datasets"][ds] = {}
            for j, name in enumerate(names):
                rec = {"n": len(ids), "fmax_map": float(np.mean([r[j][1] for r in R], axis=0).max())}
                rec.update({k: float(np.mean([r[j][0][k] for r in R])) for k in KEYS})
                res["datasets"][ds][name] = rec
                print(f"{ds:10s} {name:12s} n={rec['n']} map F^max {rec['fmax_map']:.4f} sat {rec['sat']:.3f} "
                      f"(lo {rec['sat_lo']:.3f} hi {rec['sat_hi']:.3f}, strict {rec['sat_strict']:.3f}) "
                      f"satwrong {rec['satwrong']:.4f} nll {rec['nll']:.3f}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("SATSTATS_DONE", flush=True)


if __name__ == "__main__":
    main()
