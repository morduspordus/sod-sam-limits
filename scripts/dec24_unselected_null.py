"""Dec 24 (reviews dec24f): a chance control for the PASCAL-S multi-answer scores built from whole annotated segments
that NO subject selected.

PASCAL-S's full segmentation (isoCell) splits each image into annotated segments, and each subject's answer is a union
of them. The distance-matched control of scripts/annotator_nulls.py (random_near) replaces each segment that a real
answer adds by a random non-GT segment of about the same size and distance to the GT, but that segment may be one that
other subjects selected. Here the pool is restricted to segments selected by no subject:
  unsel        any segment outside the GT that none of the 12 subjects selected
  unsel_inner  the same, without segments that come within BAND px of the image border (more object-like: background
               regions such as sky, ground, or walls usually reach the border; isoCell's outer frame is label 0)
The dropped GT segments are drawn exactly as in random_near. Each distinct real answer (IoU >= SAME counts once) is
replaced, with its support kept, N_NULL draws averaged. If the pool runs out, the answer gets fewer added segments
(counted). The real answers, levels, choice, and share of error explained are those of annotator_nulls.py; the real
shares are asserted equal to results/multi_answer/nulls.json (1e-9). Paired bootstrap over images (n_boot, rng seed).

  .venv/Scripts/python.exe -I scripts/dec24_unselected_null.py --workers 12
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

from annotator_nulls import PASCAL_MODELS, explained, model_map, segments_of
from annotator_support import iou
from multi_answer_eval import LEVELS, PASCAL, SAME, choose, level_name, pascal_answers, support
from sodsam import data, metrics

ROOT = Path(__file__).resolve().parents[1]
N_NULL = 3
K = 5
KINDS = ("unsel", "unsel_inner")
BAND = 4           # px from the image border within which a segment counts as touching it


def null_answer(L, gseg, aseg, sizes, seg_dist, pool_ids, rng):
    """random_near of annotator_nulls.py with the added segments drawn from pool_ids only."""
    drop_area = sum(sizes[s] for s in gseg - aseg)
    out = set(gseg)
    got = 0
    for s in (rng.permutation(sorted(gseg)) if gseg else []):
        if abs(got + sizes[s] - drop_area) >= abs(got - drop_area):
            continue
        out.discard(int(s))
        got += sizes[s]
    added = sorted(aseg - gseg)
    pool = np.array(sorted(pool_ids), int)
    used = np.zeros(len(pool), bool)
    short = 0
    for s in (rng.permutation(added) if added else []):
        if len(pool) == 0 or not (~used).any():
            short += 1
            continue
        cost = np.abs(np.log((seg_dist[pool] + 1) / (seg_dist[s] + 1))) + np.abs(np.log(sizes[pool] / sizes[s]))
        cost[used] = np.inf
        best = np.argsort(cost)[:K]
        best = best[np.isfinite(cost[best])]
        j = int(rng.choice(best))
        used[j] = True
        out.add(int(pool[j]))
    return (np.isin(L, list(out)) if out else np.zeros(L.shape, bool)), short, len(added)


def _image(id_, seed):
    gt = data.load_gt("PASCAL-S", id_)
    if not gt.any():
        return None
    answers = [(sj, a) for sj, a in pascal_answers(id_) if a.shape == gt.shape]
    cands = [(a, support(a, answers)) for _, a in answers if a.any()]
    with h5py.File(PASCAL / "isoCell.mat", "r") as f:
        L = f[f["isoCell"][0, int(id_) - 1]][()].T.astype(np.int64)
    assert L.shape == gt.shape, (id_, L.shape, gt.shape)
    sizes = np.bincount(L.ravel())
    gseg = segments_of(L, gt)
    any_sel = np.zeros(gt.shape, bool)
    for _, a in answers:
        any_sel |= a
    selected = segments_of(L, any_sel) if any_sel.any() else set()
    # isoCell labels the image's outer frame and the boundaries between segments 0, so a segment that reaches the
    # image border has pixels within a few pixels of it
    b = BAND
    border = set(np.unique(np.concatenate([L[:b].ravel(), L[-b:].ravel(), L[:, :b].ravel(), L[:, -b:].ravel()])).tolist()) - {0}
    cand_all = {s for s in range(1, len(sizes)) if sizes[s] > 0 and s not in gseg and s not in selected}
    pools = {"unsel": cand_all, "unsel_inner": {s for s in cand_all if s not in border}}
    d_out = cv2.distanceTransform((~gt).astype(np.uint8), cv2.DIST_L2, 5)
    seg_dist = np.full(len(sizes), np.inf)
    np.minimum.at(seg_dist, L.ravel(), d_out.ravel())
    distinct = []
    for a, s in cands:
        if all(iou(a, b) < SAME for b, _ in distinct):
            distinct.append((a, s))
    nulls, stats = {}, {}
    for kind_i, kind in enumerate(KINDS):
        rng = np.random.default_rng(seed + int(id_) + 104729 * (kind_i + 1))
        draws, short, tot = [], 0, 0
        for _ in range(N_NULL):
            nc = []
            for a, s in distinct:
                na, sh, ad = null_answer(L, gseg, segments_of(L, a), sizes, seg_dist, pools[kind], rng)
                nc.append((na, s))
                short += sh
                tot += ad
            draws.append(nc)
        nulls[kind] = draws
        stats[kind] = (short, tot, len(pools[kind]))
    rec = {"_stats": stats}
    for model in PASCAL_MODELS:
        m = model_map(model, "PASCAL-S", id_, gt.shape)
        if m is None:
            continue
        rec[model] = {"real": {q: metrics.f_curve(m, a) for q, a in choose(m, gt, cands).items()}}
        for kind in KINDS:
            rec[model][kind] = [{q: metrics.f_curve(m, a) for q, a in choose(m, gt, nc).items()} for nc in nulls[kind]]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    ref = json.loads((ROOT / "results" / "multi_answer" / "nulls.json").read_text())["multi_answer_pascal"]
    ids = data.list_ids("PASCAL-S")[:args.limit]
    with Pool(args.workers) as pool:
        recs = [r for r in pool.map(partial(_image, seed=args.seed), ids, chunksize=4) if r]
    st = {k: np.sum([r["_stats"][k] for r in recs], axis=0).tolist() for k in KINDS}
    print("added segments not replaced (pool exhausted) / total / summed pool sizes:", st, flush=True)
    rng = np.random.default_rng(args.seed)
    res = {"n_null": N_NULL, "n_boot": args.n_boot, "pool_stats": st, "models": {}}
    for model in PASCAL_MODELS:
        rs = [r[model] for r in recs if model in r]
        n = len(rs)
        out = {"n": n}
        for q in LEVELS[1:]:
            real = [x["real"] for x in rs]
            e = explained(real, q, None)
            if args.limit is None:
                r0 = ref[model][level_name(q)]["explained"]
                assert abs(e - r0) < 1e-9, (model, level_name(q), e, r0)
            rec = {"explained": e}
            null_k = {kind: [[x[kind][j] for x in rs] for j in range(N_NULL)] for kind in KINDS}
            point = {kind: float(np.mean([explained(nk, q, None) for nk in null_k[kind]])) for kind in KINDS}
            boots = {kind: [] for kind in KINDS}
            for _ in range(args.n_boot):
                idx = rng.integers(0, n, n)
                br = explained([real[i] for i in idx], q, None)
                for kind in KINDS:
                    bn = np.mean([explained([nk[i] for i in idx], q, None) for nk in null_k[kind]])
                    boots[kind].append(br - bn)
            for kind in KINDS:
                rec[kind] = point[kind]
                rec[f"diff_{kind}"] = e - point[kind]
                rec[f"diff_{kind}_ci"] = [float(np.percentile(boots[kind], 2.5)), float(np.percentile(boots[kind], 97.5))]
            out[level_name(q)] = rec
        res["models"][model] = out
        print(model, n, "; ".join(f"{k}: real {v['explained']:.1%} " + " ".join(
            f"{kind} {v[kind]:.1%} diff {v[f'diff_{kind}']:+.1%} [{v[f'diff_{kind}_ci'][0]:+.1%}, {v[f'diff_{kind}_ci'][1]:+.1%}]"
            for kind in KINDS) for k, v in out.items() if k != "n"), flush=True)
    if args.limit is None:
        od = ROOT / "results" / "dec24_unselected_null"
        od.mkdir(parents=True, exist_ok=True)
        (od / "unselected_null.json").write_text(json.dumps(res, indent=1))
        print("wrote", od / "unselected_null.json")
    else:
        print("partial run: nothing written")


if __name__ == "__main__":
    main()
