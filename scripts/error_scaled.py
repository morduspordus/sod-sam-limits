"""Error away from the outline with one binarization and scaled distance cutoffs (Dec 10 reviews).

The reviewers' points about Table far / Table 7: (1) the pixel shares use the mask thresholded at 127/255 of the
max-normalized map (error_robust.py), while the loss beside them is 1 - per-image F of the soft map, so two
binarizations are mixed; (2) the cutoff of 10 px is absolute, whatever the size of the object or the image.

Here each SOD map is binarized ONCE per dataset, at the threshold where its mean F curve peaks (the threshold that
F-max uses, metrics.f_curve convention: min-max normalized map, 256 levels). With that mask S, per image:
  loss       1 - F(S)                       (the loss of the same mask that the pixel shares count)
  wrong      pixels of S xor G, by their distance d to the contour of G
and per dataset (images with a non-empty ground truth):
  share of wrong pixels (pooled) and of the loss with d > c for the cutoffs
      absolute     c = 3, 5, 10, 20 px                      (10 px: the paper's cutoff)
      object size  c = a * r_G, r_G = sqrt(|G| / pi), a = 0.05, 0.1, 0.2, 0.3
      image size   c = b * max(H, W), b = 1%, 2.5%, 5%
  where the loss share splits each image's loss in proportion to its wrong pixels beyond the cutoff;
  the error types of error_robust.classify (paper thresholds) of S, loss-weighted.
Writes results/error_robust/<name>_scaled.json.

  python -I scripts/error_scaled.py --sod-model samba --workers 32
"""
import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import numpy as np

from error_robust import GROUPS, PAPER, classify, group_of
from sodsam import data, metrics

OUT = Path(__file__).resolve().parents[1] / "results" / "error_robust"
ABS = (3, 5, 10, 20)
OBJ = (0.05, 0.1, 0.2, 0.3)
IMG = (0.01, 0.025, 0.05)


def _load(id_, ds, sod_model):
    gt = data.load_gt(ds, id_)
    sod = data.read_png(data.run_dir(sod_model, ds, "sod") / f"{id_}.png")
    if sod.shape != gt.shape:
        sod = cv2.resize(sod, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
    return sod, gt.astype(bool)


def _curve(id_, ds, sod_model):
    sod, gt = _load(id_, ds, sod_model)
    return metrics.f_curve(sod, gt) if gt.any() else None


def _image(id_, ds, sod_model, level):
    """level: index into f_curve (0 = threshold 255); the mask is the min-max normalized map at that level."""
    sod, G = _load(id_, ds, sod_model)
    if not G.any():
        return None
    x = (metrics._minmax(sod) * 255).astype(np.uint8)
    S = x >= 255 - level                     # f_curve index i counts the pixels with x >= 255 - i
    f = float(metrics.f_curve(sod, G)[level])
    inter, s, g = int((S & G).sum()), int(S.sum()), int(G.sum())
    d_in = cv2.distanceTransform(G.astype(np.uint8), cv2.DIST_L2, 5)
    d_out = cv2.distanceTransform((~G).astype(np.uint8), cv2.DIST_L2, 5)
    dw = np.where(G, d_in, d_out)[S ^ G]
    rG = float(np.sqrt(g / np.pi))
    side = float(max(G.shape))
    cut = {f"abs{c}": float(c) for c in ABS}
    cut.update({f"obj{a}": a * rG for a in OBJ})
    cut.update({f"img{b}": b * side for b in IMG})
    return {"loss": 1.0 - f, "wrong": int(dw.size), "far": {k: int((dw > c).sum()) for k, c in cut.items()},
            "inter": inter, "s": s, "g": g, "union": int((S | G).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", required=True)
    ap.add_argument("--datasets", nargs="+", default=data.EVAL_DATASETS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N ids per dataset")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    th = tuple(PAPER[k] for k in ("iou", "cont", "pw", "ext"))
    res = {}
    with Pool(args.workers) as pool:
        for ds in args.datasets:
            ids = data.list_ids(ds)[:args.limit]
            curves = [c for c in pool.map(partial(_curve, ds=ds, sod_model=args.sod_model), ids, chunksize=16)
                      if c is not None]
            mean_curve = np.mean(curves, axis=0)
            level = int(np.argmax(mean_curve))
            recs = [r for r in pool.map(partial(_image, ds=ds, sod_model=args.sod_model, level=level), ids,
                                        chunksize=16) if r]
            fbin = 1.0 - float(np.mean([r["loss"] for r in recs]))
            assert abs(fbin - mean_curve[level]) < 1e-9, (fbin, mean_curve[level])   # the same mask as F-max
            wrong = sum(r["wrong"] for r in recs)
            loss = sum(r["loss"] for r in recs)
            far = {}
            for k in recs[0]["far"]:
                px = sum(r["far"][k] for r in recs) / max(wrong, 1)
                ls = sum(r["loss"] * r["far"][k] / r["wrong"] for r in recs if r["wrong"]) / max(loss, 1e-12)
                far[k] = {"pixels": px, "loss": ls}
            types = {g: 0.0 for g in GROUPS}
            for r in recs:
                types[group_of(classify(r, *th))] += r["loss"]
            types = {g: v / max(loss, 1e-12) for g, v in types.items()}
            res[ds] = {"n": len(recs), "level": level, "threshold": 255 - level, "Fmax": float(mean_curve[level]),
                       "far": far, "types_loss": types}
            print(f"{args.sod_model} {ds} n={len(recs)} thr={255 - level} Fmax={mean_curve[level]:.4f}", flush=True)
            print("  wrong pixels / loss beyond: " + "  ".join(f"{k} {v['pixels']:.0%}/{v['loss']:.0%}"
                                                            for k, v in far.items()), flush=True)
            print("  types (loss): " + "  ".join(f"{g} {v:.0%}" for g, v in types.items()), flush=True)
    sfx = f"_lim{args.limit}" if args.limit else ""
    (OUT / f"{args.sod_model}_scaled{sfx}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
