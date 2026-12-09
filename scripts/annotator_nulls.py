"""Chance levels and intervals for the multi-annotator evidence of the paper (Dec 8 reviews).

1. PASCAL-S agreement (pascal_agreement.py): for each image where a model adds a region E = S \\ G of at
   least 0.5% of the image, the share of E's pixels in segments chosen by >= 3 of 12 subjects. Two chance
   levels, each the mean over up to 10 copies of E with at most 10% of a copy on S | G: (a) E translated to
   random positions in the image ("background"); (b) E rotated about the ground truth's centroid by a random
   angle ("same distance", inverse-mapped with cv2.warpAffine, so each pixel keeps its distance to the
   object's center and the copy has no holes). Per error type and model, on the images where both exist,
   with a bootstrap interval of real minus (b).
2. DUT-OMRON fixations (annotator_support.py): for images of the part/whole type with the model mask
   larger (whole_of_gt), the share of images whose added region holds at least one fixation, with the same
   two chance levels and interval.
3. Multi-answer scores (multi_answer_eval.py, PASCAL-S): the share of the F^max error explained at each
   level, with a 95% bootstrap interval over images, and a control in which every DISTINCT real answer
   (answers with IoU >= SAME count once) is replaced by a random answer that differs from the ground truth by
   about the same area: the segments the answer adds to the GT's segments are replaced by random segments
   outside the GT, and the GT segments it drops by random GT segments, each taken only if it brings the
   running area closer to the target. The random answer keeps the real answer's support. The difference
   real - random has a paired bootstrap interval (same image resample for both).

  python -I scripts/annotator_nulls.py --workers 6
"""
import argparse
import json
import zlib
import sys
from collections import defaultdict
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import h5py
import numpy as np
import scipy.io as sio

from annotator_support import BOX, FIX, iou, map_path
from error_types import classify
from multi_answer_eval import LEVELS, PASCAL, SAME, choose, level_name, pascal_answers, support
from pascal_agreement import GRADED
from sodsam import data, metrics

OUT = Path(__file__).resolve().parents[1] / "results" / "multi_answer" / "nulls.json"
PASCAL_MODELS = ["samba", "selfreformer", "mdsam", "vscode", "vstpp"]
OMRON_MODELS = ["samba", "selfreformer", "birefnet", "mdsam", "vscode", "vstpp"]
N_SHIFT = 10
N_NULL = 3


def model_map(model, ds, id_, shape):
    p = map_path(model, ds, id_)
    if not p.exists():
        return None
    m = data.read_png(p)
    if m.shape != shape:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return m


def thresholded(m):
    return m.astype(np.float64) / (m.max() + 1e-13) >= 127 / 255 if m.max() > 0 else np.zeros(m.shape, bool)


def shifts(E, forbid, rng):
    """Up to N_SHIFT copies of E translated inside the image with at most 10% of E on forbid."""
    ys, xs = np.nonzero(E)
    h, w = E.shape
    out = []
    for _ in range(20 * N_SHIFT):
        dy = rng.integers(-ys.min(), h - ys.max())
        dx = rng.integers(-xs.min(), w - xs.max())
        if dy == 0 and dx == 0:
            continue
        y2, x2 = ys + dy, xs + dx
        if forbid[y2, x2].mean() <= 0.1:
            out.append((y2, x2))
            if len(out) == N_SHIFT:
                break
    return out


def rotations(E, center, forbid, rng):
    """Distance-matched null: up to N_SHIFT copies of E rotated about `center` (the ground truth's centroid) by
    a random angle of 30 to 330 degrees, so that each pixel keeps its distance to the object's center. Copies
    must lie inside the image with at most 10% of E on forbid."""
    h, w = E.shape
    cy, cx = center
    area = int(E.sum())
    src = E.astype(np.uint8)
    out = []
    for _ in range(20 * N_SHIFT):
        ang = rng.uniform(30, 330)
        M = cv2.getRotationMatrix2D((float(cx), float(cy)), ang, 1.0)
        # warpAffine maps every target pixel back into E (inverse mapping): no holes, no duplicates
        R = cv2.warpAffine(src, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 0
        if R.sum() < 0.97 * area:          # part of the rotated region fell outside the image
            continue
        y2, x2 = np.nonzero(R)
        if forbid[y2, x2].mean() <= 0.1:
            out.append((y2, x2))
            if len(out) == N_SHIFT:
                break
    return out


def centroid(g):
    ys, xs = np.nonzero(g)
    return ys.mean(), xs.mean()


def _pascal_agree(id_, seed):
    g = data.load_gt("PASCAL-S", id_)
    if not g.any():
        return None
    a = data.read_png(GRADED / f"{id_}.png").astype(np.float64) / 255.0
    rng = np.random.default_rng(seed + int(id_))
    rec = {}
    for model in PASCAL_MODELS:
        m = model_map(model, "PASCAL-S", id_, g.shape)
        if m is None:
            continue
        S = thresholded(m)
        E = S & ~g
        if E.sum() < 0.005 * g.size:
            continue
        real = float((a[E] >= 3 / 12 - 1e-6).mean())
        sh = shifts(E, S | g, rng)
        null = float(np.mean([(a[y, x] >= 3 / 12 - 1e-6).mean() for y, x in sh])) if sh else None
        ro = rotations(E, centroid(g), S | g, rng)
        ring = float(np.mean([(a[y, x] >= 3 / 12 - 1e-6).mean() for y, x in ro])) if ro else None
        rec[model] = {"cat": classify(S, g)[0], "real": real, "null": null, "null_ring": ring}
    return rec


def _omron_fix(id_, seed):
    g = data.load_gt("DUT-OMRON", id_)
    if not g.any() or not (FIX / f"{id_}.mat").exists():
        return None
    fx = sio.loadmat(FIX / f"{id_}.mat")["s"].astype(int)
    fx = fx[fx[:, 2] > 0]
    hit = np.zeros(g.shape, np.int32)
    np.add.at(hit, (np.clip(fx[:, 1] - 1, 0, g.shape[0] - 1), np.clip(fx[:, 0] - 1, 0, g.shape[1] - 1)), 1)
    rng = np.random.default_rng(seed + zlib.crc32(id_.encode()))
    rec = {}
    for model in OMRON_MODELS:
        m = model_map(model, "DUT-OMRON", id_, g.shape)
        if m is None:
            continue
        S = thresholded(m)
        cat = classify(S, g)[0]
        E = S & ~g
        if cat != "whole_of_gt" or E.sum() < 0.005 * g.size:
            continue
        sh = shifts(E, S | g, rng)
        ro = rotations(E, centroid(g), S | g, rng)
        rec[model] = {"real": bool(hit[E].sum() > 0),
                      "null": float(np.mean([hit[y, x].sum() > 0 for y, x in sh])) if sh else None,
                      "null_ring": float(np.mean([hit[y, x].sum() > 0 for y, x in ro])) if ro else None,
                      "area": float(E.mean())}
    return rec


# ---------------------------------------------------------------- multi-answer with random answers

def segments_of(L, mask):
    """Segment labels whose pixels are mostly inside mask."""
    labs, cnt = np.unique(L[mask], return_counts=True)
    tot = np.bincount(L.ravel())
    return {int(l) for l, c in zip(labs, cnt) if l > 0 and c >= 0.5 * tot[l]}


def random_like(L, gseg, aseg, sizes, rng):
    """Random answer: GT segments, minus random GT segments of about the area dropped by the answer, plus random
    non-GT segments of about the area it adds. Segments are visited in random order and taken only if they bring
    the running area closer to the target, so the area matches without the overshoot of the last segment."""
    add_area = sum(sizes[s] for s in aseg - gseg)
    drop_area = sum(sizes[s] for s in gseg - aseg)
    out = set(gseg)
    for pool, area, op in ((sorted(gseg), drop_area, "drop"),
                           (sorted(s for s in range(1, len(sizes)) if s not in gseg and sizes[s] > 0), add_area, "add")):
        got = 0
        for s in (rng.permutation(pool) if pool else []):
            if abs(got + sizes[s] - area) >= abs(got - area):
                continue
            if op == "drop":
                out.discard(int(s))
            else:
                out.add(int(s))
            got += sizes[s]
    return np.isin(L, list(out)) if out else np.zeros(L.shape, bool)


def random_near(L, gseg, aseg, sizes, seg_dist, rng, k=5):
    """Distance-matched random answer (Dec 9 reviews): as random_like for the GT segments the answer drops, but
    each segment the answer ADDS is replaced by a random non-GT segment of about the same distance to the GT
    and the same size: among the unused non-GT segments that the answer does not add, one of the k with the
    smallest |log(distance ratio)| + |log(size ratio)| (distances + 1 px). seg_dist: distance of a segment's
    nearest pixel to the GT. On 150 PASCAL-S images the added pixels of these answers lie at a median 63 px from
    the GT (real answers 65 px, random_like 72 px)."""
    drop_area = sum(sizes[s] for s in gseg - aseg)
    out = set(gseg)
    got = 0
    for s in (rng.permutation(sorted(gseg)) if gseg else []):
        if abs(got + sizes[s] - drop_area) >= abs(got - drop_area):
            continue
        out.discard(int(s))
        got += sizes[s]
    added = sorted(aseg - gseg)
    pool = np.array([s for s in range(1, len(sizes)) if s not in gseg and s not in aseg and sizes[s] > 0], int)
    used = np.zeros(len(pool), bool)
    for s in (rng.permutation(added) if added else []):
        if not (~used).any():
            break
        cost = (np.abs(np.log((seg_dist[pool] + 1) / (seg_dist[s] + 1))) + np.abs(np.log(sizes[pool] / sizes[s])))
        cost[used] = np.inf
        best = np.argsort(cost)[:k]
        best = best[np.isfinite(cost[best])]
        j = int(rng.choice(best))
        used[j] = True
        out.add(int(pool[j]))
    return np.isin(L, list(out)) if out else np.zeros(L.shape, bool)


def _multi(id_, seed):
    gt = data.load_gt("PASCAL-S", id_)
    if not gt.any():
        return None
    answers = [(sj, a) for sj, a in pascal_answers(id_) if a.shape == gt.shape]
    cands = [(a, support(a, answers)) for _, a in answers if a.any()]
    with h5py.File(PASCAL / "isoCell.mat", "r") as f:
        L = f[f["isoCell"][0, int(id_) - 1]][()].T.astype(np.int64)
    sizes = np.bincount(L.ravel())
    gseg = segments_of(L, gt)
    rng = np.random.default_rng(seed + int(id_))
    # one random answer per DISTINCT real answer (several subjects giving the same answer count once),
    # with that answer's support, so that the null admits as many alternatives as the real data
    distinct = []
    for a, s in cands:
        if all(iou(a, b) < SAME for b, _ in distinct):
            distinct.append((a, s))
    nulls = []
    for _ in range(N_NULL):
        nulls.append([(random_like(L, gseg, segments_of(L, a), sizes, rng), s) for a, s in distinct])
    # distance-matched random answers (separate generator, so the first null is unchanged)
    rng_near = np.random.default_rng(seed + int(id_) + 7919)
    d_out = cv2.distanceTransform((~gt).astype(np.uint8), cv2.DIST_L2, 5)
    seg_dist = np.full(len(sizes), np.inf)          # distance of a segment's nearest pixel to the GT
    np.minimum.at(seg_dist, L.ravel(), d_out.ravel())
    nulls_near = [[(random_near(L, gseg, segments_of(L, a), sizes, seg_dist, rng_near), s) for a, s in distinct]
                  for _ in range(N_NULL)]
    rec = {}
    for model in PASCAL_MODELS:
        m = model_map(model, "PASCAL-S", id_, gt.shape)
        if m is None:
            continue
        real = {q: metrics.f_curve(m, a) for q, a in choose(m, gt, cands).items()}
        null = [{q: metrics.f_curve(m, a) for q, a in choose(m, gt, nc).items()} for nc in nulls]
        near = [{q: metrics.f_curve(m, a) for q, a in choose(m, gt, nc).items()} for nc in nulls_near]
        rec[model] = {"real": real, "null": null, "null_near": near}
    return rec


def boot_ci(values, rng, n_boot=2000):
    """Mean and 95% bootstrap interval (over images) of per-image values."""
    v = np.asarray(values, float)
    b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)]
    return [float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def explained(curves_by_img, q, base_q=None):
    c = np.mean([x[q] for x in curves_by_img], axis=0).max()
    b = np.mean([x[base_q] for x in curves_by_img], axis=0).max()
    return (c - b) / max(1 - b, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    res = {}
    rng_b = np.random.default_rng(args.seed + 1)
    with Pool(args.workers) as pool:
        # 1. PASCAL-S agreement
        recs = [r for r in pool.map(partial(_pascal_agree, seed=args.seed), data.list_ids("PASCAL-S"), chunksize=8) if r]
        groups = {"whole_of_gt": "whole (part/whole, larger model mask)", "other_object": "other object",
                  "boundary": "boundary"}
        res["pascal_agreement"] = {}
        for model in PASCAL_MODELS:
            out = {}
            for c, name in groups.items():
                xs = [r[model] for r in recs if model in r and r[model]["cat"] == c
                      and r[model]["null"] is not None and r[model]["null_ring"] is not None]
                if xs:
                    out[c] = {"n": len(xs), "real": float(np.mean([x["real"] for x in xs])),
                              "null": float(np.mean([x["null"] for x in xs])),
                              "null_ring": float(np.mean([x["null_ring"] for x in xs])),
                              "ci_real_minus_ring": boot_ci([x["real"] - x["null_ring"] for x in xs], rng_b)}
            res["pascal_agreement"][model] = out
            print(f"PASCAL-S agreement {model}: " + "; ".join(
                f"{c} n={v['n']} real {v['real']:.0%} background {v['null']:.0%} same distance {v['null_ring']:.0%}"
                for c, v in out.items()), flush=True)
        # 2. DUT-OMRON fixations
        recs = [r for r in pool.map(partial(_omron_fix, seed=args.seed), data.list_ids("DUT-OMRON"), chunksize=16) if r]
        res["omron_fixation"] = {}
        for model in OMRON_MODELS:
            xs = [r[model] for r in recs if model in r and r[model]["null"] is not None
                  and r[model]["null_ring"] is not None]
            if xs:
                res["omron_fixation"][model] = {"n": len(xs), "real": float(np.mean([x["real"] for x in xs])),
                                                "null": float(np.mean([x["null"] for x in xs])),
                                                "null_ring": float(np.mean([x["null_ring"] for x in xs])),
                                                "ci_real_minus_ring": boot_ci([x["real"] - x["null_ring"] for x in xs],
                                                                              rng_b)}
                v = res["omron_fixation"][model]
                print(f"DUT-OMRON fixation {model}: n={v['n']} added region fixated {v['real']:.0%}, "
                      f"moved to the background {v['null']:.0%}, rotated at the same distance {v['null_ring']:.0%} "
                      f"(real - rotated {v['ci_real_minus_ring']})", flush=True)
        # 3. multi-answer with intervals and random answers
        recs = [r for r in pool.map(partial(_multi, seed=args.seed), data.list_ids("PASCAL-S"), chunksize=4) if r]
        rng = np.random.default_rng(args.seed)
        res["multi_answer_pascal"] = {}
        for model in PASCAL_MODELS:
            rs = [r[model] for r in recs if model in r]
            n = len(rs)
            out = {"n": n}
            for q in LEVELS[1:]:
                real = [x["real"] for x in rs]
                nul = [[x["null"][k] for x in rs] for k in range(N_NULL)]
                near = [[x["null_near"][k] for x in rs] for k in range(N_NULL)]
                e = explained(real, q, None)
                nulls = [explained(nk, q, None) for nk in nul]
                nears = [explained(nk, q, None) for nk in near]
                boot, boot_d, boot_dn = [], [], []
                for _ in range(args.n_boot):       # paired over images: the same resample for real and random
                    idx = rng.integers(0, n, n)
                    br = explained([real[i] for i in idx], q, None)
                    bn = np.mean([explained([nk[i] for i in idx], q, None) for nk in nul])
                    bnn = np.mean([explained([nk[i] for i in idx], q, None) for nk in near])
                    boot.append(br)
                    boot_d.append(br - bn)
                    boot_dn.append(br - bnn)
                pc = lambda b: [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
                out[level_name(q)] = {"explained": e, "ci": pc(boot),
                                      "random_answers": float(np.mean(nulls)),
                                      "diff": float(e - np.mean(nulls)), "diff_ci": pc(boot_d),
                                      "random_near": float(np.mean(nears)),
                                      "diff_near": float(e - np.mean(nears)), "diff_near_ci": pc(boot_dn)}
            res["multi_answer_pascal"][model] = out
            print(f"multi-answer PASCAL-S {model}: " + "; ".join(
                f"{k} {v['explained']:.0%} [{v['ci'][0]:.0%}, {v['ci'][1]:.0%}] random {v['random_answers']:.0%} "
                f"diff {v['diff']:+.0%} [{v['diff_ci'][0]:+.0%}, {v['diff_ci'][1]:+.0%}] near {v['random_near']:.0%} "
                f"diff {v['diff_near']:+.0%} [{v['diff_near_ci'][0]:+.0%}, {v['diff_near_ci'][1]:+.0%}]"
                for k, v in out.items() if k != "n"), flush=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
