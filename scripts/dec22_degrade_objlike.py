"""Dec 22 (draft7 review, major 4): out-of-fold maps of DUTS-TR degraded with object-like errors to the accuracy of
the half models' maps on MSRA-B4K, for the decoder retraining of jobs/dec21_vst/degrade_ft.sbatch.

Fold A's early checkpoints were too accurate (F^max .960-.962 vs .966 at epoch 50; target .927, results/
dec22_degrade/prep.json), so the errors are made instead. On fold A's predicted half of DUTS-TR (the samba_oof maps
there are fold A's epoch-50 maps, checked by dec22_degrade_prep.py), each image gets ONE candidate corruption built
from SAM's loose automatic masks (scripts/dec22_auto_ids.py), with F = the map binarized at 128:
  drop  an automatic mask lying >= 90% inside F, with 15-60% of F's area: the map is set to 0 there (a missed part);
  add   an automatic mask lying >= 90% outside F, with 15-100% of F's area, drawn among the K=3 nearest to F (median
        distance of its pixels to F): the map is set there to the median map value inside F (a wrong object).
The type is drawn 50/50 among those available (seeded by the image id). Each image also gets a fixed uniform u; the
images with u < p are corrupted, and p is the smallest value whose mean-curve F^max reaches the target (nested in p,
so the corrupted set grows monotonically). Images without a candidate stay clean and are counted.
Writes output/samba_oofobj/DUTS-TR/sod/<id>.png for the predicted half, links every other dataset to output/samba,
writes results/dec22_degrade/odd_ids.txt and results/dec22_degrade/objlike.json.

  python -I scripts/dec22_degrade_objlike.py --workers 15
"""
import argparse
import hashlib
import json
import os
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

from sodsam import data, metrics

ROOT = Path(__file__).resolve().parents[1]
FOLD = Path(os.path.expanduser("~/samba/Samba/rgb_dataset/DUTS-TR-A"))
TAG = "samba_oofobj"
K = 3
OTHERS = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS", "MSOD", "MSRA-B1K", "MSRA-B4K", "SOC-Val"]


def auto_masks(id_, shape):
    z = np.load(data.OUT_ROOT / "sam_auto_loose" / "DUTS-TR" / f"{id_}.npz")
    h2, w2 = (int(v) for v in z["shape"])
    H, W = (int(v) for v in z["full_shape"])
    assert (H, W) == shape, (id_, (H, W), shape)
    half = np.unpackbits(z["masks"], axis=-1)[..., :w2].astype(bool)
    assert half.shape[1:] == (h2, w2), (id_, half.shape, h2, w2)
    return np.repeat(np.repeat(half, 2, axis=1), 2, axis=2)[:, :H, :W]


def _image(id_):
    gt = data.load_gt("DUTS-TR", id_)
    m = data.read_png(data.run_dir("samba_oof", "DUTS-TR", "sod") / f"{id_}.png")
    assert m.shape == gt.shape, (id_, m.shape, gt.shape)
    fg = m >= 128
    a = int(fg.sum())
    rng = np.random.default_rng(int(hashlib.md5(id_.encode()).hexdigest()[:8], 16) + 7919)
    u = float(rng.random())
    opts = {}
    if a > 0:
        auto = auto_masks(id_, gt.shape)
        drop = [x for x in auto if x.any() and (x & fg).sum() >= 0.9 * x.sum() and 0.15 * a <= x.sum() <= 0.6 * a]
        if drop:
            opts["drop"] = drop[int(rng.integers(len(drop)))]
        add = [x for x in auto if x.any() and (x & ~fg).sum() >= 0.9 * x.sum() and 0.15 * a <= x.sum() <= a]
        if add:
            d = cv2.distanceTransform((~fg).astype(np.uint8), cv2.DIST_L2, 5)
            near = np.argsort([np.median(d[x]) for x in add])[:K]
            opts["add"] = add[int(near[int(rng.integers(len(near)))])]
    kind = None
    c = m
    if opts:
        kind = sorted(opts)[int(rng.integers(len(opts)))]
        c = m.copy()
        if kind == "drop":
            c[opts["drop"]] = 0
        else:
            c[opts["add"] & ~fg] = int(np.median(m[fg]))
    return id_, u, kind, metrics.f_curve(m, gt), metrics.f_curve(c, gt), (c if kind else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry", action="store_true", help="choose p and report, write nothing")
    ap.add_argument("--test", type=int, default=0, help="> 0: code test on the first N ids with masks (dry)")
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    prep = json.loads((ROOT / "results" / "dec22_degrade" / "prep.json").read_text())
    target = prep["target_msra_b4k_half"]
    test_a = {Path(l.split()[0]).stem for l in (FOLD / "test.txt").read_text().splitlines() if l.strip()}
    ids = [i for i in data.list_ids("DUTS-TR") if i in test_a]
    assert len(ids) == prep["n"], (len(ids), prep["n"])
    if args.test:
        have = data.OUT_ROOT / "sam_auto_loose" / "DUTS-TR"
        ids = [i for i in ids if (have / f"{i}.npz").exists()][: args.test]
        args.dry = True
    with Pool(args.workers) as pool:
        recs = pool.map(_image, ids, chunksize=16)
    clean = np.array([r[3] for r in recs])
    corr = np.array([r[4] for r in recs])
    f0 = float(clean.mean(0).max())
    assert args.test or abs(f0 - prep["oof_ep50"]) < 1e-9, (f0, prep["oof_ep50"])
    u = np.array([r[1] for r in recs])
    has = np.array([r[2] is not None for r in recs])
    order = np.argsort(u)
    cur = clean.sum(0)
    p_idx, fp = None, f0
    for n, j in enumerate(order, 1):                 # corrupt the images in order of u
        cur = cur - clean[j] + corr[j]
        fp = float((cur / len(ids)).max())
        if fp <= target:
            p_idx = n
            break
    assert p_idx is not None, f"all corruptions reach only F^max {fp:.4f} > target {target:.4f}"
    chosen = set(order[:p_idx].tolist())
    kinds = [recs[j][2] for j in chosen]
    res = {"target": target, "clean": f0, "achieved": fp, "p": float(u[order[p_idx - 1]]), "n": len(ids),
           "n_corrupted": int(sum(k is not None for k in kinds)), "drop": kinds.count("drop"),
           "add": kinds.count("add"), "no_candidate_total": int((~has).sum()),
           "no_candidate_in_chosen": kinds.count(None)}
    print(json.dumps(res), flush=True)
    od = ROOT / "results" / "dec22_degrade"
    if args.dry:
        return
    out = data.run_dir(TAG, "DUTS-TR", "sod")
    assert not out.exists(), out
    out.mkdir(parents=True)
    for j, r in enumerate(recs):
        id_, c = r[0], r[5]
        if j in chosen and c is not None:
            data.write_png(out / f"{id_}.png", c)
        else:
            os.link(data.run_dir("samba_oof", "DUTS-TR", "sod") / f"{id_}.png", out / f"{id_}.png")
    for ds in OTHERS:
        link = data.OUT_ROOT / TAG / ds
        if not link.exists():
            os.symlink(data.OUT_ROOT / "samba" / ds, link)
    (od / "odd_ids.txt").write_text("\n".join(ids) + "\n")
    # check: F^max of the written maps
    chk = float(np.mean([metrics.f_curve(data.read_png(out / f"{i}.png"), data.load_gt("DUTS-TR", i))
                         for i in ids], axis=0).max())
    assert abs(chk - fp) < 1e-9, (chk, fp)
    res["written_check"] = chk
    (od / "objlike.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {len(ids)} maps to {out} (F^max {chk:.4f}); linked {OTHERS}; wrote {od / 'odd_ids.txt'}")


if __name__ == "__main__":
    main()
