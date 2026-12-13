"""Dec 13 reviews (IJCV Q6, TVC minor 8): why does the distance-matched random answer (random_near) explain less of
the error than the first random answer (random_like), although its added segments lie closer to the object?

The two differ in three ways. random_like (1) may re-pick the very segments the real answer adds, (2) matches only
the total added area, visiting all non-GT segments in random order, and (3) ignores distance. random_near excludes
the answer's own segments, replaces each added segment one-to-one by size, and matches the distance. Variants:

  like       random_like as in the paper
  like_excl  random_like with the answer's own added segments removed from the pool
  size_only  one-to-one replacement matched by size only (random_near without the distance term)
  near       random_near as in the paper

Per variant and model: the share of the F^max error explained at the quarter level and with any answer (as in
annotator_nulls.py, three draws averaged), plus per random answer the number of added segments, the share of its
added area made of the real answer's own added segments, and the median distance of its added pixels to the GT.

  python -I scripts/null_decomp.py --workers 12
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
import h5py
import numpy as np

from annotator_nulls import (N_NULL, PASCAL_MODELS, explained, model_map, random_like, random_near,
                             segments_of)
from annotator_support import iou
from multi_answer_eval import LEVELS, PASCAL, SAME, choose, pascal_answers, support
from sodsam import data, metrics

OUT = Path(__file__).resolve().parents[1] / "results" / "multi_answer" / "null_decomp.json"
VARIANTS = ["like", "like_excl", "size_only", "near"]
QS = [0.25, 0.0]


def random_like_excl(L, gseg, aseg, sizes, rng):
    """random_like, but the answer's own added segments are never added."""
    L2 = L.copy()
    own = sorted(aseg - gseg)
    if own:
        L2[np.isin(L, own)] = 0          # hide them from the add pool (label 0 is never a segment)
    sizes2 = np.bincount(L2.ravel(), minlength=len(sizes))
    sizes2[0] = sizes[0]
    # the target added area is still the real answer's
    add_area = sum(sizes[s] for s in aseg - gseg)
    drop_area = sum(sizes[s] for s in gseg - aseg)
    out = set(gseg)
    for pool, area, op in ((sorted(gseg), drop_area, "drop"),
                           (sorted(s for s in range(1, len(sizes2)) if s not in gseg and sizes2[s] > 0), add_area,
                            "add")):
        got = 0
        for s in (rng.permutation(pool) if pool else []):
            if abs(got + sizes2[s] - area) >= abs(got - area):
                continue
            if op == "drop":
                out.discard(int(s))
            else:
                out.add(int(s))
            got += sizes2[s]
    return np.isin(L, list(out)) if out else np.zeros(L.shape, bool)


def random_size(L, gseg, aseg, sizes, seg_dist, rng):
    """random_near without the distance term: each added segment replaced by one of the 5 closest in size."""
    flat = np.zeros_like(seg_dist)
    flat[~np.isfinite(seg_dist)] = np.inf
    return random_near(L, gseg, aseg, sizes, flat, rng)


def _img(id_, seed):
    gt = data.load_gt("PASCAL-S", id_)
    if not gt.any():
        return None
    answers = [(sj, a) for sj, a in pascal_answers(id_) if a.shape == gt.shape]
    cands = [(a, support(a, answers)) for _, a in answers if a.any()]
    with h5py.File(PASCAL / "isoCell.mat", "r") as f:
        L = f[f["isoCell"][0, int(id_) - 1]][()].T.astype(np.int64)
    sizes = np.bincount(L.ravel())
    gseg = segments_of(L, gt)
    distinct = []
    for a, s in cands:
        if all(iou(a, b) < SAME for b, _ in distinct):
            distinct.append((a, s))
    d_out = cv2.distanceTransform((~gt).astype(np.uint8), cv2.DIST_L2, 5)
    seg_dist = np.full(len(sizes), np.inf)
    np.minimum.at(seg_dist, L.ravel(), d_out.ravel())
    gen = {
        "like": lambda a, r: random_like(L, gseg, a, sizes, r),
        "like_excl": lambda a, r: random_like_excl(L, gseg, a, sizes, r),
        "size_only": lambda a, r: random_size(L, gseg, a, sizes, seg_dist, r),
        "near": lambda a, r: random_near(L, gseg, a, sizes, seg_dist, r),
    }
    stats = {v: {"n_add": [], "own_share": [], "dist": []} for v in VARIANTS}
    stats["real"] = {"n_add": [], "dist": []}
    nulls = {}
    for vi, v in enumerate(VARIANTS):
        rng = np.random.default_rng(seed + int(id_) + 1000 * vi)
        draws = []
        for _ in range(N_NULL):
            one = []
            for a, s in distinct:
                aseg = segments_of(L, a)
                r = gen[v](aseg, rng)
                one.append((r, s))
                rseg = segments_of(L, r)
                added = sorted(rseg - gseg)
                stats[v]["n_add"].append(len(added))
                own = aseg - gseg
                tot = sum(sizes[x] for x in added)
                if tot > 0:
                    stats[v]["own_share"].append(sum(sizes[x] for x in added if x in own) / tot)
                    stats[v]["dist"].append(float(np.median(d_out[np.isin(L, added)])))
            draws.append(one)
        nulls[v] = draws
    for a, s in distinct:
        added = sorted(segments_of(L, a) - gseg)
        stats["real"]["n_add"].append(len(added))
        if added:
            stats["real"]["dist"].append(float(np.median(d_out[np.isin(L, added)])))
    rec = {"stats": stats, "models": {}}
    for model in PASCAL_MODELS:
        m = model_map(model, "PASCAL-S", id_, gt.shape)
        if m is None:
            continue
        out = {"real": {q: metrics.f_curve(m, a) for q, a in choose(m, gt, cands).items()}}
        for v in VARIANTS:
            out[v] = [{q: metrics.f_curve(m, a) for q, a in choose(m, gt, nc).items()} for nc in nulls[v]]
        rec["models"][model] = out
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    ids = data.list_ids("PASCAL-S")
    if args.limit:
        ids = ids[:args.limit]
    with Pool(args.workers) as pool:
        recs = [r for r in pool.map(partial(_img, seed=args.seed), ids, chunksize=4) if r]
    res = {"n_images": len(recs), "stats": {}, "explained": {}}
    for v in VARIANTS + ["real"]:
        st = {k: [x for r in recs for x in r["stats"][v][k]] for k in recs[0]["stats"][v]}
        res["stats"][v] = {k: (float(np.mean(x)) if k != "dist" else float(np.median(x))) for k, x in st.items() if x}
        print(v, {k: round(x, 3) for k, x in res["stats"][v].items()}, flush=True)
    for model in PASCAL_MODELS:
        rs = [r["models"][model] for r in recs if model in r["models"]]
        out = {}
        for q in QS:
            row = {"real": explained([x["real"] for x in rs], q, None)}
            for v in VARIANTS:
                row[v] = float(np.mean([explained([x[v][k] for x in rs], q, None) for k in range(N_NULL)]))
            out["quarter" if q == 0.25 else "any"] = row
        res["explained"][model] = out
        print(model, {k: {kk: f"{vv:.1%}" for kk, vv in v.items()} for k, v in out.items()}, flush=True)
    OUT.write_text(json.dumps(res, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
