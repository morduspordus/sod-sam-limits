"""Dec 22 (draft7 review, major 6): an object-like chance control for the multi-answer scores on PASCAL-S.

The controls of scripts/annotator_nulls.py build random answers from the image's segments (isoCell), which are less
object-like than people's answers. Here every DISTINCT real answer (IoU >= SAME counts once, as there) is replaced by
an answer built from SAM's automatic masks (sam_auto_loose: 32x32 grid, looser thresholds, 29-40 masks per image),
which are object-like by construction:
  start from the ground truth G;
  if the real answer drops pixels of G (area d = |G \\ A|): remove one automatic mask lying inside G (>= 90% of it in
     G), drawn among the K whose area is closest to d (|log area ratio|);
  if the real answer adds pixels outside G (area a = |A \\ G|, median distance r of these pixels to G): add the part
     outside G of one automatic mask lying mostly outside G (>= 50% of it outside), drawn among the K closest in
     |log(outside area / a)| + |log((median distance + 1) / (r + 1))|.
The random answer keeps the real answer's support, so the null admits as many alternatives as the real data. N_NULL
draws per image, averaged. Real answers, levels, choice and the share of error explained are exactly those of
annotator_nulls.py; the real values are asserted equal to results/multi_answer/nulls.json (1e-9).
Diagnostics: how often a side had no candidate (that side is then left as G), and the median area ratio and distance
of the added parts, real vs object-like.

  .venv/Scripts/python.exe -I scripts/dec22_objectlike_null.py --workers 14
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

from annotator_nulls import PASCAL_MODELS, explained, model_map
from multi_answer_eval import LEVELS, SAME, choose, level_name, pascal_answers, support
from annotator_support import iou
from sodsam import data, metrics

ROOT = Path(__file__).resolve().parents[1]
N_NULL = 3
K = 3


def auto_masks(id_, shape):
    z = np.load(data.OUT_ROOT / "sam_auto_loose" / "PASCAL-S" / f"{id_}.npz")
    h2, w2 = (int(v) for v in z["shape"])
    H, W = (int(v) for v in z["full_shape"])
    assert (H, W) == shape, (id_, (H, W), shape)
    half = np.unpackbits(z["masks"], axis=-1)[..., :w2].astype(bool)
    assert half.shape[1:] == (h2, w2), (id_, half.shape, h2, w2)
    return np.repeat(np.repeat(half, 2, axis=1), 2, axis=2)[:, :H, :W]


def objectlike(gt, a, auto, d_out, rng, stats):
    out = gt.copy()
    drop = gt & ~a
    add = a & ~gt
    if drop.any():
        cand = [m for m in auto if m.any() and (m & gt).sum() >= 0.9 * m.sum()]
        if cand:
            cost = np.array([abs(np.log(m.sum() / drop.sum())) for m in cand])
            j = int(rng.choice(np.argsort(cost)[:K]))
            out &= ~cand[j]
        else:
            stats["no_drop"] += 1
    if add.any():
        r = float(np.median(d_out[add]))
        cand = [m & ~gt for m in auto if m.any() and (m & ~gt).sum() >= 0.5 * m.sum()]
        if cand:
            cost = np.array([abs(np.log(c.sum() / add.sum())) + abs(np.log((np.median(d_out[c]) + 1) / (r + 1)))
                             for c in cand])
            j = int(rng.choice(np.argsort(cost)[:K]))
            out |= cand[j]
            stats["area_ratio"].append(float(cand[j].sum() / add.sum()))
            stats["dist_real"].append(r)
            stats["dist_obj"].append(float(np.median(d_out[cand[j]])))
        else:
            stats["no_add"] += 1
    return out


def _image(id_, seed):
    gt = data.load_gt("PASCAL-S", id_)
    if not gt.any():
        return None
    answers = [(sj, a) for sj, a in pascal_answers(id_) if a.shape == gt.shape]
    cands = [(a, support(a, answers)) for _, a in answers if a.any()]
    distinct = []
    for a, s in cands:
        if all(iou(a, b) < SAME for b, _ in distinct):
            distinct.append((a, s))
    auto = auto_masks(id_, gt.shape)
    d_out = cv2.distanceTransform((~gt).astype(np.uint8), cv2.DIST_L2, 5)
    rng = np.random.default_rng(seed + int(id_) + 104729)
    stats = {"no_drop": 0, "no_add": 0, "area_ratio": [], "dist_real": [], "dist_obj": [], "n": len(distinct)}
    nulls = [[(objectlike(gt, a, auto, d_out, rng, stats), s) for a, s in distinct] for _ in range(N_NULL)]
    rec = {"_stats": stats}
    for model in PASCAL_MODELS:
        m = model_map(model, "PASCAL-S", id_, gt.shape)
        if m is None:
            continue
        real = {q: metrics.f_curve(m, a) for q, a in choose(m, gt, cands).items()}
        obj = [{q: metrics.f_curve(m, a) for q, a in choose(m, gt, nc).items()} for nc in nulls]
        rec[model] = {"real": real, "obj": obj}
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    ref = json.loads((ROOT / "results" / "multi_answer" / "nulls.json").read_text())["multi_answer_pascal"]
    with Pool(args.workers) as pool:
        recs = [r for r in pool.map(partial(_image, seed=args.seed), data.list_ids("PASCAL-S"), chunksize=4) if r]
    st = [r["_stats"] for r in recs]
    n_ans = sum(s["n"] for s in st) * N_NULL
    diag = {"answers": n_ans, "no_drop_candidate": sum(s["no_drop"] for s in st),
            "no_add_candidate": sum(s["no_add"] for s in st),
            "median_area_ratio": float(np.median([x for s in st for x in s["area_ratio"]])),
            "median_dist_real": float(np.median([x for s in st for x in s["dist_real"]])),
            "median_dist_obj": float(np.median([x for s in st for x in s["dist_obj"]]))}
    print("diagnostics", diag, flush=True)
    rng = np.random.default_rng(args.seed)
    res = {"diagnostics": diag, "models": {}}
    for model in PASCAL_MODELS:
        rs = [r[model] for r in recs if model in r]
        n = len(rs)
        assert n == ref[model]["n"], (model, n, ref[model]["n"])
        out = {"n": n}
        for q in LEVELS[1:]:
            real = [x["real"] for x in rs]
            obj = [[x["obj"][k] for x in rs] for k in range(N_NULL)]
            e = explained(real, q, None)
            assert abs(e - ref[model][level_name(q)]["explained"]) < 1e-9, (model, q, e)
            eo = float(np.mean([explained(o, q, None) for o in obj]))
            bd = []
            for _ in range(args.n_boot):
                idx = rng.integers(0, n, n)
                br = explained([real[i] for i in idx], q, None)
                bo = np.mean([explained([o[i] for i in idx], q, None) for o in obj])
                bd.append(br - bo)
            out[level_name(q)] = {"explained": e, "objectlike": eo, "diff": e - eo,
                                  "diff_ci": [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
                                  "random_answers": ref[model][level_name(q)]["random_answers"],
                                  "random_near": ref[model][level_name(q)]["random_near"]}
        res["models"][model] = out
        print(f"{model}: " + "; ".join(
            f"{k} real {v['explained']:.1%} object-like {v['objectlike']:.1%} (segments {v['random_answers']:.1%}, "
            f"near {v['random_near']:.1%}) diff {v['diff']:+.1%} [{v['diff_ci'][0]:+.1%}, {v['diff_ci'][1]:+.1%}]"
            for k, v in out.items() if k != "n"), flush=True)
    print("check ok: real shares = nulls.json")
    (ROOT / "results" / "multi_answer" / "objectlike_null.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
