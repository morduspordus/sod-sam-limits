"""Two labs on 3.8K images: MSRA-B (masks of Jiang et al. 2013) and MSRA10K (masks of Cheng et al. 2015) share
most of their images (Dec 9 reviews, TPAMI: a larger sample for the two-lab comparison of Table 6).

Duplicates are found as in duplicates.py (8x8 thumbnail neighbours, 32x32 correlation >= 0.97, aspect within 3%).
MSRA-B images that also appear in DUTS-TR (the SOD models' training set) are dropped, and so are the MSRA-B
images that list_ids() excludes as duplicates of benchmark images (they have no SOD maps). For each remaining
image, with the MSRA-B mask A as the reference (the masks the vote is tuned on), the MSRA10K mask B is scored
like a prediction (trimap IoU in the 5 px band of A's contour, boundary F with a 3 px tolerance, region IoU), and
so are, on the same images, the SOD map at 1/2 (as in Table 6) and SAM's most confident mask (zoom-in prompt).
--reverse uses MSRA10K as the reference instead. Subsets: all pairs, and the pairs on which the labs agree on
the object (IoU(A, B) >= 0.85). Paired bootstrap (images, 2000 resamples, rng 0) of SOD map minus other lab.

  python -I scripts/two_lab_msra.py --workers 8 [--reverse]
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

from duplicates import SETS, _thumb, load_mask
from review2 import bscores
from review_eval import binarize, contour, dist_to
from sodsam import data, pipeline

RES = Path(__file__).resolve().parents[1] / "results"
MODELS = ("samba", "selfreformer")


def images(ds):
    img_dir = SETS[ds][0]
    return [(ds, p.stem, p) for p in sorted(img_dir.iterdir())
            if p.suffix.lower() in (".jpg", ".png", ".bmp") and load_mask_file(ds, p.stem)]


def load_mask_file(ds, id_):
    from duplicates import mask_file
    return mask_file(ds, id_)


def match(items, th):
    """Cross-dataset duplicate pairs (index pairs into items), as duplicates.py."""
    from sklearn.neighbors import NearestNeighbors
    X8 = np.stack([t[0] for t in th])
    _, idx = NearestNeighbors(n_neighbors=8).fit(X8).kneighbors(X8)
    pairs = set()
    for i, row in enumerate(idx):
        for j in row[1:]:
            a, b = sorted((i, int(j)))
            if items[a][0] != items[b][0] and abs(th[a][2] / th[b][2] - 1) < 0.03 \
                    and float(th[a][1] @ th[b][1]) >= 0.97:
                pairs.add((a, b))
    return pairs


def _score(item, reverse, subset_of):
    msra_b, msra10k = item
    A = data.load_gt("MSRA-B", msra_b).astype(bool)
    B = load_mask("MSRA10K", msra10k)
    if reverse:
        A, B = B, A
    if B.shape != A.shape:
        B = cv2.resize(B.astype(np.float32), (A.shape[1], A.shape[0]), interpolation=cv2.INTER_LINEAR) >= 0.5
    if not A.any() or not B.any():
        return None
    dA = dist_to(contour(A))
    r = {"msra_b": msra_b, "msra10k": msra10k, "lab": bscores(B, A, dA)}
    ds = subset_of[msra_b]
    for m in MODELS:
        inp = pipeline.load_inputs(m, ds, "mask_zoom", msra_b, _score.scores[m][ds])
        sod, sam = inp["sod"], inp["sam"]
        if sod.shape != A.shape:          # only in --reverse, where A is the MSRA10K mask
            sod = cv2.resize(sod, (A.shape[1], A.shape[0]), interpolation=cv2.INTER_LINEAR)
            sam = [cv2.resize(s.astype(np.uint8), (A.shape[1], A.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                   for s in sam]
        r[m] = {"sod_t128": bscores(binarize(sod), A, dA),
                "sam_conf": bscores(sam[int(np.argmax(inp["scores"]))].astype(bool), A, dA)}
    return r


def _init(scores):
    _score.scores = scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reverse", action="store_true", help="MSRA10K masks as the reference")
    ap.add_argument("--keep-msra1k", action="store_true", help="keep the MSRA1K images (same masks in both)")
    args = ap.parse_args()
    items = [x for ds in ("MSRA-B", "MSRA10K", "DUTS-TR") for x in images(ds)]
    with Pool(args.workers) as pool:
        th = pool.map(_thumb, [p for _, _, p in items], chunksize=64)
    keep = [i for i, t in enumerate(th) if t is not None]
    items, th = [items[i] for i in keep], [th[i] for i in keep]
    pairs = match(items, th)
    by = {}
    for a, b in pairs:
        key = tuple(sorted((items[a][0], items[b][0])))
        by.setdefault(key, []).append((items[a][1], items[b][1]) if items[a][0] == key[0] else (items[b][1], items[a][1]))
    print({k: len(v) for k, v in by.items()}, flush=True)
    in_dutstr = {msra_b for _, msra_b in by.get(("DUTS-TR", "MSRA-B"), [])}     # pairs are (DUTS-TR id, MSRA-B id)
    subset_of = {i: s for s in ("MSRA-B1K", "MSRA-B4K") for i in data.list_ids(s)}
    # MSRA1K images (Achanta et al.) carry the same mask in MSRA-B and MSRA10K (mean IoU .988): not two labs
    msra1k = {p.stem for p in SETS["MSRA1K"][0].iterdir()}
    raw = by[("MSRA-B", "MSRA10K")]
    cands, n_dtr, n_excl, n_1k = {}, 0, 0, 0
    for b_id, k_id in sorted(raw):
        if b_id in in_dutstr:
            n_dtr += 1
            continue
        if b_id not in subset_of:
            n_excl += 1
            continue
        if b_id in msra1k and not args.keep_msra1k:
            n_1k += 1
            continue
        cands.setdefault(b_id, k_id)          # one MSRA10K partner per MSRA-B image
    print(f"MSRA-B/MSRA10K pairs {len(raw)}; dropped {n_dtr} in DUTS-TR, {n_excl} excluded, {n_1k} in MSRA1K; "
          f"{len(cands)} images", flush=True)
    scores = {m: {s: pipeline.load_scores(m, s, "mask_zoom") for s in ("MSRA-B1K", "MSRA-B4K")} for m in MODELS}
    with Pool(args.workers, initializer=_init, initargs=(scores,)) as pool:
        recs = [r for r in pool.map(partial(_score, reverse=args.reverse, subset_of=subset_of), sorted(cands.items()),
                                    chunksize=16) if r]
    rng = np.random.default_rng(0)
    summary = {"pairs_found": len(raw), "dropped_dutstr": n_dtr, "dropped_excluded": n_excl, "dropped_msra1k": n_1k,
               "reference": "MSRA10K" if args.reverse else "MSRA-B"}
    for subset, sel in (("same object (IoU >= .85)", [r for r in recs if r["lab"]["iou"] >= 0.85]), ("all", recs)):
        s = {"n": len(sel), "other lab": {k: float(np.mean([r["lab"][k] for r in sel])) for k in ("tiou5", "bf", "iou")}}
        for m in MODELS:
            for k in ("sod_t128", "sam_conf"):
                s[f"{m} {k}"] = {mm: float(np.mean([r[m][k][mm] for r in sel])) for mm in ("tiou5", "bf", "iou")}
            for mm in ("tiou5", "bf"):
                d = np.array([r[m]["sod_t128"][mm] - r["lab"][mm] for r in sel])
                boot = d[rng.integers(0, len(d), size=(2000, len(d)))].mean(1)
                s[f"{m} diff {mm}"] = {"mean": float(d.mean()),
                                       "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
        summary[subset] = s
        print(f"== {subset}: n={s['n']}")
        for k, v in s.items():
            if k == "n":
                continue
            if "diff" in k:
                print(f"   {k:24s} {v['mean']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")
            else:
                print(f"   {k:24s} tIoU5 {v['tiou5']:.3f}  BF {v['bf']:.3f}  IoU {v['iou']:.3f}")
    # are the labs independent? near-identical masks, and images that are also in MSRA1K (Achanta et al.'s masks)
    msra1k = {p.stem for p in SETS["MSRA1K"][0].iterdir()} if SETS["MSRA1K"][0].exists() else set()
    lab_iou = np.array([r["lab"]["iou"] for r in recs])
    in1k = np.array([r["msra_b"] in msra1k for r in recs])
    summary["independence"] = {"share_iou_ge_0.99": float((lab_iou >= 0.99).mean()),
                               "share_iou_ge_0.98": float((lab_iou >= 0.98).mean()),
                               "n_in_msra1k": int(in1k.sum()),
                               "mean_iou_in_msra1k": float(lab_iou[in1k].mean()) if in1k.any() else None,
                               "mean_iou_not_in_msra1k": float(lab_iou[~in1k].mean()),
                               "iou_quantiles": np.percentile(lab_iou, [5, 25, 50, 75, 95]).tolist()}
    print("independence", json.dumps(summary["independence"]), flush=True)
    summary["records"] = [{"msra_b": r["msra_b"], "msra10k": r["msra10k"], "lab": r["lab"],
                           **{m: r[m]["sod_t128"] for m in MODELS}} for r in recs]
    (RES / f"two_lab_msra{'_rev' if args.reverse else ''}.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
