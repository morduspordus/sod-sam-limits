"""How precise are the ground-truth outlines? (Dec 8 reviews)

Images that appear in two datasets carry two masks drawn by different labs (scripts/duplicates.py). With the
evaluation dataset's mask A as the reference, the other lab's mask B is scored like a prediction, with the
boundary measures of review_eval.py (trimap IoU within 5 px of A's contour, boundary F with a 3 px tolerance)
and the region IoU. On the same images, the SOD map (at half its maximum and at its dataset F^max threshold),
SAM's most confident mask (zoom-in prompt) and the graph cut are scored against A. Restricted to the pairs on
which the labs agree on the object (IoU(A, B) >= 0.85), the human row is the precision of the reference
outlines: a model whose outline is as close to A as B is cannot be shown to be better by these labels.

  python -I scripts/two_lab_floor.py
"""
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import numpy as np

from duplicates import load_mask
from review_eval import binarize, boundary_scores, contour, dist_to, levels
from sodsam import data, pipeline

RES = Path(__file__).resolve().parents[1] / "results"
EVAL = {"ECSSD", "HKU-IS", "PASCAL-S", "DUTS-TE", "DUT-OMRON", "MSOD"}
MODELS = ("samba", "selfreformer")


def measures(P, A, dA):
    b = boundary_scores(P, A, dA)
    u = np.count_nonzero(P | A)
    return {"tiou5": b["tiou5"], "bf": b["bf"], "iou": np.count_nonzero(P & A) / u if u else 1.0}


def main():
    pairs = json.loads((RES / "duplicates" / "duplicates.json").read_text())["model"]
    seen, items = set(), []
    for x in pairs:
        other = "MSRA-B" if x["other"].startswith("MSRA-B") else x["other"]
        key = (x["eval"], x["id"], other)
        # DUTS-TR masks are the SOD models' training labels for these very images: not an independent lab
        if x["eval"] in EVAL and key not in seen and other != "DUTS-TR":
            seen.add(key)
            items.append((x["eval"], x["id"], other, x["other_id"] if other == x["other"] else None, x))
    thr = {}
    for m in MODELS:
        for ds in EVAL:
            p = RES / "review2" / f"{m}_{ds}.pkl"
            if p.exists():
                thr[m, ds] = pickle.load(open(p, "rb"))["thr"]
    scores = {m: {} for m in MODELS}
    rows = defaultdict(list)
    for ds, id_, other, other_id, x in items:
        A = data.load_gt(ds, id_)
        if not A.any():
            continue
        if other_id is None:                   # MSRA-B1K / B4K ids are MSRA-B ids
            other_id = x["other_id"]
        try:
            B = load_mask(other if other != "MSRA-B" else x["other"], other_id)
            if B.shape != A.shape:          # the duplicates differ by a uniform rescale: resize smoothly
                B = cv2.resize(B.astype(np.float32), (A.shape[1], A.shape[0]), interpolation=cv2.INTER_LINEAR) >= 0.5
        except Exception as e:
            print("skip", ds, id_, other, e)
            continue
        dA = dist_to(contour(A))
        agree = measures(B, A, dA)
        r = {"ds": ds, "id": id_, "other": other, "lab": agree}
        for m in MODELS:
            if m not in scores or (m, ds) not in thr:
                continue
            if m not in scores:
                continue
            if ds not in scores[m]:
                scores[m][ds] = pipeline.load_scores(m, ds, "mask_zoom")
            inp = pipeline.load_inputs(m, ds, "mask_zoom", id_, scores[m][ds])
            sod = inp["sod"]
            out = {"sod_t128": measures(levels(sod) >= 128, A, dA),   # as Table 6 (min-max normalized)
                   "sod_fmax": measures(levels(sod) >= thr[m, ds], A, dA),
                   "sam_conf": measures(inp["sam"][int(np.argmax(inp["scores"]))].astype(bool), A, dA)}
            gc = data.run_dir(m, ds, "gc_zoom") / f"{id_}.png"
            if gc.exists():
                out["gc"] = measures(data.read_png(gc) > 0, A, dA)
            r[m] = out
        rows[ds].append(r)
    # one record per image: an image with masks from two other labs (e.g. MSOD and MSRA-B for an ECSSD image)
    # gets the mean of their scores, so that counts and the bootstrap are over images, not pairs. For the
    # "same object" subset, the pairs are filtered first (only labs that agree with the reference), then merged.
    def merge(pairs):
        by_id = defaultdict(list)
        for r in pairs:
            by_id[r["id"]].append(r)
        merged = []
        for id_, rs in by_id.items():
            r = dict(rs[0])
            r["lab"] = {k: float(np.mean([x["lab"][k] for x in rs])) for k in rs[0]["lab"]}
            r["other"] = "+".join(sorted({x["other"] for x in rs}))
            merged.append(r)
        return merged
    summary = {}
    for ds, rs in sorted(rows.items()):
        for subset, sel in (("same object (IoU >= .85)", merge([r for r in rs if r["lab"]["iou"] >= 0.85])),
                            ("all", merge(rs))):
            if not sel:
                continue
            s = {"n": len(sel), "other lab": {k: float(np.mean([r["lab"][k] for r in sel])) for k in ("tiou5", "bf", "iou")}}
            for m in MODELS:
                for k in ("sod_t128", "sod_fmax", "sam_conf", "gc"):
                    v = [r[m][k] for r in sel if m in r and k in r[m]]
                    if v:
                        s[f"{m} {k}"] = {mm: float(np.mean([x[mm] for x in v])) for mm in ("tiou5", "bf", "iou")}
            # paired bootstrap (images) of SOD map at 1/2 minus the other lab's mask
            rng = np.random.default_rng(0)
            for m in MODELS:
                pr = [(r[m]["sod_t128"], r["lab"]) for r in sel if m in r]
                if not pr:
                    continue
                for mm in ("tiou5", "bf"):
                    dif = np.array([a[mm] - b[mm] for a, b in pr])
                    boot = [dif[rng.integers(0, len(dif), len(dif))].mean() for _ in range(2000)]
                    s[f"{m} diff {mm}"] = {"mean": float(dif.mean()), "ci": [float(np.percentile(boot, 2.5)),
                                                                             float(np.percentile(boot, 97.5))]}
            summary[f"{ds} | {subset}"] = s
            print(f"== {ds} ({subset}), n={s['n']}, other labs: {sorted({r['other'] for r in sel})}")
            for k, v in s.items():
                if k == "n":
                    continue
                if "diff" in k:
                    print(f"   {k:24s} {v['mean']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")
                else:
                    print(f"   {k:24s} tIoU5 {v['tiou5']:.3f}  BF {v['bf']:.3f}  IoU {v['iou']:.3f}")
    (RES / "two_lab_floor.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
