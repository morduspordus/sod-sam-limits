"""Dec 24 (review dec24e M5): dose-response version of scripts/dec23_degrade_samba.py. The target F^max per dataset is
F_samba - FRAC * (F_samba - F_selfreformer), so FRAC = 1 is the Dec 23 run (reproduced exactly with --frac 1 --dry);
the corruption, the candidate regions (SAM's loose automatic masks or colour regions), the per-image random draws and
the fixed order are unchanged, so a larger FRAC corrupts a superset of the images of a smaller one.
Writes output/<samba_obj|samba_col>_fNNN/<ds>/sod and results/dec24_dose/degrade_<tag>.json.

Original description: Samba's maps degraded with object-like errors to SelfReformer's F^max, on the
vote's tuning sets and the five benchmarks, as a new SOD model `samba_obj` for the vote pipeline (run_sam.py
mask_zoom, tune2.py, fuse_eval.py). Does the vote gain more from SAM when Samba's maps are as accurate as
SelfReformer's, with Samba's calibration kept?

The corruption is that of scripts/dec22_degrade_objlike.py (the map-accuracy control of the decoder), per image, with
F = the map at 128 and SAM's loose automatic masks (output/sam_auto_loose/<ds>, scripts/run_sam_extra.py):
  drop  an automatic mask lying >= 90% inside F, with 15-60% of F's area: the map is set to 0 there;
  add   an automatic mask lying >= 90% outside F, with 15-100% of F's area, among the K=3 nearest to F (median
        distance of its pixels to F): the map is set there to its median value inside F.
The type is drawn 50/50 among those available (seeded by md5 of dataset/id). Per dataset, the images are corrupted in
the order of a fixed uniform u per image until the mean-curve F^max reaches SelfReformer's F^max on that dataset.
Images without a candidate stay clean and are counted.
Checks (asserted): Samba's and SelfReformer's F^max equal results/dec18_headroom/headroom.json on the benchmarks
(1e-9), and the written maps' F^max equals the achieved one.
Writes output/samba_obj/<ds>/sod/<id>.png (hardlinks for clean images) and results/dec23_degrade_samba/degrade.json.

  python -I scripts/dec23_degrade_samba.py --workers 30 [--dry] [--datasets ...]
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
TAG = "samba_obj"
SOURCE = os.environ.get("DEGRADE_SOURCE", "sam")   # "sam": SAM's loose automatic masks; "color": colour regions
TAGS = {"sam": "samba_obj", "color": "samba_col", "morph": "samba_mor"}
# Dec 24 (reviews dec24f): "morph", errors that follow no segment boundary: per image one of dilation, erosion
# (elliptical structuring element of radius r) or Gaussian blur (sigma r) of the whole map, drawn uniformly, with
# r = max(2, round(MORPH_RHO * sqrt(area of the map at 128))).
MORPH_RHO = float(os.environ.get("MORPH_RHO", "0.08"))
MORPH_KINDS = ("blur", "dilate", "erode")
K = 3
TUNE = ["MSOD", "MSRA-B1K", "MSRA-B4K"]
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]


def auto_masks(ds, id_, shape):
    z = np.load(data.OUT_ROOT / "sam_auto_loose" / ds / f"{id_}.npz")
    h2, w2 = (int(v) for v in z["shape"])
    H, W = (int(v) for v in z["full_shape"])
    assert (H, W) == shape, (ds, id_, (H, W), shape)
    half = np.unpackbits(z["masks"], axis=-1)[..., :w2].astype(bool)
    assert half.shape[1:] == (h2, w2), (ds, id_, half.shape, h2, w2)
    return np.repeat(np.repeat(half, 2, axis=1), 2, axis=2)[:, :H, :W]


def color_regions(ds, id_, shape):
    """Dec 23 (review i, major 3): candidate regions that owe nothing to SAM. The image, at most 320 px on its longer
    side, is clustered in Lab colour by k-means with k = 4, 8 and 16 (k-means++, 3 attempts, seeded by the id), and
    every 8-connected component of a cluster with at least 0.1% of the image is a region, upsampled (nearest)."""
    img = data.load_image(ds, id_)
    H, W = shape
    assert img.shape[:2] == (H, W), (ds, id_, img.shape, shape)
    s = min(1.0, 320 / max(H, W))
    small = cv2.resize(img, (max(1, round(W * s)), max(1, round(H * s))), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    seed = int(hashlib.md5(f"col/{ds}/{id_}".encode()).hexdigest()[:7], 16)   # < 2^28 (cv2 takes a C int)
    regions = []
    for k in (4, 8, 16):
        cv2.setRNGSeed(seed + k)
        _, lab_ids, _ = cv2.kmeans(lab, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 3,
                                   cv2.KMEANS_PP_CENTERS)
        lbl = lab_ids.reshape(small.shape[:2])
        for c in range(k):
            n, cc = cv2.connectedComponents((lbl == c).astype(np.uint8), connectivity=8)
            for j in range(1, n):
                r = cc == j
                if r.sum() >= 0.001 * r.size:
                    regions.append(r)
    return [cv2.resize(r.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool) for r in regions]


def _image(id_, ds):
    gt = data.load_gt(ds, id_)
    m = data.read_png(data.run_dir("samba", ds, "sod") / f"{id_}.png")
    sr = data.read_png(data.run_dir("selfreformer", ds, "sod") / f"{id_}.png")
    assert m.shape == gt.shape == sr.shape, (ds, id_, m.shape, gt.shape, sr.shape)
    fg = m >= 128
    a = int(fg.sum())
    rng = np.random.default_rng(int(hashlib.md5(f"{ds}/{id_}".encode()).hexdigest()[:8], 16) + 7919)
    u = float(rng.random())
    opts = {}
    if a > 0 and SOURCE == "morph":
        r = max(2, round(MORPH_RHO * np.sqrt(a)))
        kind = MORPH_KINDS[int(rng.integers(len(MORPH_KINDS)))]
        if kind == "blur":
            c = cv2.GaussianBlur(m, (0, 0), sigmaX=r)
        else:
            se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            c = cv2.dilate(m, se) if kind == "dilate" else cv2.erode(m, se)
        assert c.dtype == m.dtype and c.shape == m.shape
        return (id_, u, kind, metrics.f_curve(m, gt), metrics.f_curve(c, gt), metrics.f_curve(sr, gt), c)
    if a > 0 and SOURCE != "morph":
        auto = auto_masks(ds, id_, gt.shape) if SOURCE == "sam" else color_regions(ds, id_, gt.shape)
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
    return (id_, u, kind, metrics.f_curve(m, gt), metrics.f_curve(c, gt), metrics.f_curve(sr, gt),
            (c if kind else None))


def degrade(pool, ds, dry, H, fracs):
    ids = data.list_ids(ds)
    recs = pool.map(partial(_image, ds=ds), ids, chunksize=16)
    return {fr: degrade_frac(recs, ids, ds, dry, H, fr) for fr in fracs}


def degrade_frac(recs, ids, ds, dry, H, FRAC):
    clean = np.array([r[3] for r in recs])
    corr = np.array([r[4] for r in recs])
    f0 = float(clean.mean(0).max())
    target_sr = float(np.array([r[5] for r in recs]).mean(0).max())
    target = f0 - FRAC * (f0 - target_sr)
    if ds in BENCH:
        assert abs(f0 - H["samba"][ds]["sod"]) < 1e-9, (ds, f0, H["samba"][ds]["sod"])
        assert abs(target_sr - H["selfreformer"][ds]["sod"]) < 1e-9, (ds, target_sr, H["selfreformer"][ds]["sod"])
    assert target < f0, (ds, target, f0)
    u = np.array([r[1] for r in recs])
    has = np.array([r[2] is not None for r in recs])
    order = np.argsort(u)
    cur = clean.sum(0)
    p_idx, fp = None, f0
    for n, j in enumerate(order, 1):
        cur = cur - clean[j] + corr[j]
        fp = float((cur / len(ids)).max())
        if fp <= target:
            p_idx = n
            break
    if p_idx is None and dry:
        res = {"frac": FRAC, "target": target, "achieved": fp, "n_corrupted": int(has.sum()), "n": len(ids), "unreachable": True}
        print(ds, json.dumps(res), flush=True)
        return res
    assert p_idx is not None, f"{ds}: all corruptions reach only F^max {fp:.4f} > target {target:.4f}"
    chosen = set(order[:p_idx].tolist())
    kinds = [recs[j][2] for j in chosen]
    res = {"frac": FRAC, "target": target, "target_selfreformer": target_sr, "clean_samba": f0, "achieved": fp, "p": float(u[order[p_idx - 1]]),
           "n": len(ids), "n_corrupted": int(sum(k is not None for k in kinds)), "drop": kinds.count("drop"),
           "add": kinds.count("add"), "no_candidate_total": int((~has).sum()),
           "no_candidate_in_chosen": kinds.count(None), **{k: kinds.count(k) for k in MORPH_KINDS}}
    print(ds, json.dumps(res), flush=True)
    if dry:
        return res
    out = data.run_dir(tag(FRAC), ds, "sod")
    assert not out.exists(), out
    out.mkdir(parents=True)
    for j, r in enumerate(recs):
        id_, c = r[0], r[6]
        if j in chosen and c is not None:
            data.write_png(out / f"{id_}.png", c)
        else:
            os.link(data.run_dir("samba", ds, "sod") / f"{id_}.png", out / f"{id_}.png")
    chk = float(np.mean([metrics.f_curve(data.read_png(out / f"{i}.png"), data.load_gt(ds, i)) for i in ids],
                        axis=0).max())
    assert abs(chk - fp) < 1e-9, (ds, chk, fp)
    res["written_check"] = chk
    return res


def tag(frac):
    return f"{TAGS[SOURCE]}_f{round(frac * 100):03d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--datasets", nargs="+", default=TUNE + BENCH)
    ap.add_argument("--dry", action="store_true", help="choose p per dataset and report, write nothing")
    ap.add_argument("--source", choices=["sam", "color", "morph"], default="sam")
    ap.add_argument("--frac", type=float, nargs="+", required=True)
    args = ap.parse_args()
    global SOURCE
    SOURCE = args.source
    os.environ["DEGRADE_SOURCE"] = SOURCE      # spawned workers (Windows) re-import the module and read it
    assert metrics.BETA2 == 0.3
    H = json.loads((ROOT / "results" / "dec18_headroom" / "headroom.json").read_text())
    od = ROOT / "results" / "dec24_dose"
    od.mkdir(parents=True, exist_ok=True)
    res = {}
    with Pool(args.workers) as pool:
        for ds in args.datasets:
            res[ds] = degrade(pool, ds, args.dry, H, args.frac)
    for fr in args.frac:
        rf = {d: res[d][fr] for d in res}
        if not args.dry:
            f = od / f"degrade_{tag(fr)}.json"
            assert not f.exists(), f
            f.write_text(json.dumps(rf, indent=1))
            print("wrote", f)
        print("SUMMARY", tag(fr), json.dumps({d: [round(r["target"], 4), round(r["achieved"], 4), r["n_corrupted"], r["n"],
                                               r.get("unreachable", False)] for d, r in rf.items()}), flush=True)


if __name__ == "__main__":
    main()
