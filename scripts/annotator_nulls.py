"""Chance levels and intervals for the multi-annotator evidence of the paper (Dec 8 reviews).

1. PASCAL-S agreement (pascal_agreement.py): for each image where a model adds a region E = S \\ G of at
   least 0.5% of the image, the share of E's pixels in segments chosen by >= 3 of 12 subjects. Chance
   level: E shifted to random positions in the background (inside the image, at most 10% of it on S | G),
   the same share at the shifted positions (mean over up to 10 shifts). Per error type and model.
2. DUT-OMRON fixations (annotator_support.py): for images of the part/whole type with the model mask
   larger (whole_of_gt), the share of images whose added region holds at least one fixation; chance level
   with the same shifts.
3. Multi-answer scores (multi_answer_eval.py, PASCAL-S): the share of the F^max error explained at each
   level, with a 95% bootstrap interval over images, and a control in which every subject's answer is
   replaced by a random answer that differs from the ground truth by the same area: the segments the
   answer adds to the GT's segments are replaced by random segments outside the GT of about the same
   total area, and the GT segments it drops by random GT segments of about the same area. The control
   keeps each answer's support, so it admits the same number of alternatives at each level.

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

from annotator_support import BOX, FIX, map_path
from error_types import classify
from multi_answer_eval import LEVELS, PASCAL, choose, level_name, pascal_answers, support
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
        rec[model] = {"cat": classify(S, g)[0], "real": real, "null": null}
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
        rec[model] = {"real": bool(hit[E].sum() > 0),
                      "null": float(np.mean([hit[y, x].sum() > 0 for y, x in sh])) if sh else None,
                      "area": float(E.mean())}
    return rec


# ---------------------------------------------------------------- multi-answer with random answers

def segments_of(L, mask):
    """Segment labels whose pixels are mostly inside mask."""
    labs, cnt = np.unique(L[mask], return_counts=True)
    tot = np.bincount(L.ravel())
    return {int(l) for l, c in zip(labs, cnt) if l > 0 and c >= 0.5 * tot[l]}


def random_like(L, gseg, aseg, sizes, rng):
    """Random answer: GT segments, minus random GT segments of the area dropped by the answer, plus random
    non-GT segments of the area it adds."""
    add_area = sum(sizes[s] for s in aseg - gseg)
    drop_area = sum(sizes[s] for s in gseg - aseg)
    out = set(gseg)
    for pool, area, op in ((sorted(gseg), drop_area, "drop"),
                           (sorted(s for s in range(1, len(sizes)) if s not in gseg and sizes[s] > 0), add_area, "add")):
        got = 0
        for s in rng.permutation(pool) if pool else []:
            if got >= area:
                break
            if op == "drop":
                out.discard(int(s))
            else:
                out.add(int(s))
            got += sizes[s]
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
    nulls = []
    for _ in range(N_NULL):
        nulls.append([(random_like(L, gseg, segments_of(L, a), sizes, rng), s) for a, s in cands])
    rec = {}
    for model in PASCAL_MODELS:
        m = model_map(model, "PASCAL-S", id_, gt.shape)
        if m is None:
            continue
        real = {q: metrics.f_curve(m, a) for q, a in choose(m, gt, cands).items()}
        null = [{q: metrics.f_curve(m, a) for q, a in choose(m, gt, nc).items()} for nc in nulls]
        rec[model] = {"real": real, "null": null}
    return rec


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
    with Pool(args.workers) as pool:
        # 1. PASCAL-S agreement
        recs = [r for r in pool.map(partial(_pascal_agree, seed=args.seed), data.list_ids("PASCAL-S"), chunksize=8) if r]
        groups = {"whole_of_gt": "whole (part/whole, larger model mask)", "other_object": "other object",
                  "boundary": "boundary"}
        res["pascal_agreement"] = {}
        for model in PASCAL_MODELS:
            out = {}
            for c, name in groups.items():
                xs = [r[model] for r in recs if model in r and r[model]["cat"] == c and r[model]["null"] is not None]
                if xs:
                    out[c] = {"n": len(xs), "real": float(np.mean([x["real"] for x in xs])),
                              "null": float(np.mean([x["null"] for x in xs]))}
            res["pascal_agreement"][model] = out
            print(f"PASCAL-S agreement {model}: " + "; ".join(
                f"{c} n={v['n']} real {v['real']:.0%} chance {v['null']:.0%}" for c, v in out.items()), flush=True)
        # 2. DUT-OMRON fixations
        recs = [r for r in pool.map(partial(_omron_fix, seed=args.seed), data.list_ids("DUT-OMRON"), chunksize=16) if r]
        res["omron_fixation"] = {}
        for model in OMRON_MODELS:
            xs = [r[model] for r in recs if model in r and r[model]["null"] is not None]
            if xs:
                res["omron_fixation"][model] = {"n": len(xs), "real": float(np.mean([x["real"] for x in xs])),
                                                "null": float(np.mean([x["null"] for x in xs]))}
                v = res["omron_fixation"][model]
                print(f"DUT-OMRON fixation {model}: n={v['n']} added region fixated {v['real']:.0%}, "
                      f"shifted (chance) {v['null']:.0%}", flush=True)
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
                e = explained(real, q, None)
                boot = []
                for _ in range(args.n_boot):
                    idx = rng.integers(0, n, n)
                    boot.append(explained([real[i] for i in idx], q, None))
                nulls = [explained([x["null"][k] for x in rs], q, None) for k in range(N_NULL)]
                out[level_name(q)] = {"explained": e, "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                                      "random_answers": float(np.mean(nulls))}
            res["multi_answer_pascal"][model] = out
            print(f"multi-answer PASCAL-S {model}: " + "; ".join(
                f"{k} {v['explained']:.0%} [{v['ci'][0]:.0%}, {v['ci'][1]:.0%}] random {v['random_answers']:.0%}"
                for k, v in out.items() if k != "n"), flush=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
