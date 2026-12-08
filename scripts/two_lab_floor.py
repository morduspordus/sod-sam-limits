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
        if x["eval"] in EVAL and key not in seen:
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
            B = load_mask(other if other != "MSRA-B" else x["other"], other_id, A.shape)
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
            out = {"sod_t128": measures(binarize(sod), A, dA),
                   "sod_fmax": measures(levels(sod) >= thr[m, ds], A, dA),
                   "sam_conf": measures(inp["sam"][int(np.argmax(inp["scores"]))].astype(bool), A, dA)}
            gc = data.run_dir(m, ds, "gc_zoom") / f"{id_}.png"
            if gc.exists():
                out["gc"] = measures(data.read_png(gc) > 0, A, dA)
            r[m] = out
        rows[ds].append(r)
    summary = {}
    for ds, rs in sorted(rows.items()):
        for subset, sel in (("same object (IoU >= .85)", [r for r in rs if r["lab"]["iou"] >= 0.85]), ("all", rs)):
            if not sel:
                continue
            s = {"n": len(sel), "other lab": {k: float(np.mean([r["lab"][k] for r in sel])) for k in ("tiou5", "bf", "iou")}}
            for m in MODELS:
                for k in ("sod_t128", "sod_fmax", "sam_conf", "gc"):
                    v = [r[m][k] for r in sel if m in r and k in r[m]]
                    if v:
                        s[f"{m} {k}"] = {mm: float(np.mean([x[mm] for x in v])) for mm in ("tiou5", "bf", "iou")}
            summary[f"{ds} | {subset}"] = s
            print(f"== {ds} ({subset}), n={s['n']}, other labs: {sorted({r['other'] for r in sel})}")
            for k, v in s.items():
                if k != "n":
                    print(f"   {k:24s} tIoU5 {v['tiou5']:.3f}  BF {v['bf']:.3f}  IoU {v['iou']:.3f}")
    (RES / "two_lab_floor.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
