"""Round-5 reviews, experiment 2: is SAM's outline on the high-resolution sets limited by the 1024-pixel working
resolution? Every map is scored at FULL resolution against the full-resolution GT.

Maps per image (output/<model>/<ds>/...):
  sod          the SOD map thresholded at one half (levels() >= 128, as the paper's "SOD, 1/2")
  sam1k        SAM 2.1's most confident mask of the paper's pipeline (zoom-in prompt on the 1024-px copy,
               <ds>-1k/sam_mask_zoom), upsampled to full resolution (nearest)
  hq1k         the same with HQ-SAM 2 (<ds>-1k/sam_mask_zoom_hq)
  native       SAM 2.1 at native resolution: 1024-px crops along the SOD boundary (run_sam_stitch.py), each
               crop's most confident mask, Gaussian-weighted stitching (stitch_gauss); outside the crops the
               SOD mask
  native_hq    the same with HQ-SAM 2 (stitch_gauss_hq)
  vote_native  the paper's vote at full resolution with the native crops' counts (gc_full_crops)
  vote_1k      the same with the 1K masks' counts only (gc_full_global)
A missing map is skipped for that image (it then misses from that row's mean; n is reported per row).

Measures, at two tolerances: "rel" scales the paper's 1K tolerances to the full image (BF within 3 s and trimap
IoU within 5 s pixels, s = longest side / 1024, the bands of Table S-hr), "abs" uses 3 and 5 pixels at full
resolution. Plus F_beta of the binary mask (beta^2 = 0.3) and the per-image oracle of {sod, native}.
Paired bootstrap (2000 resamples of images) for native - sod, native - sam1k, native_hq - native.

  python scripts/hr_native_outline.py --models birefnet isnet --workers 8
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

from review_eval import contour, dist_to, levels
from sodsam import data

SETS = {"birefnet": ["DIS-TE1", "DIS-TE2", "DIS-TE3", "DIS-TE4", "HRSOD-TE", "UHRSD-TE"],
        "isnet": ["DIS-TE1", "DIS-TE2", "DIS-TE3", "DIS-TE4"]}
MAPS = ("sod", "sam1k", "hq1k", "native", "native_hq", "vote_native", "vote_1k")
PAIRS = (("native", "sod"), ("native", "sam1k"), ("native_hq", "native"), ("hq1k", "sam1k"),
         ("vote_native", "vote_1k"), ("vote_native", "sod"))
OUT = Path(__file__).resolve().parents[1] / "results" / "dec9c"


def f_beta(M, G):
    tp = np.count_nonzero(M & G)
    den = 1.3 * tp + 0.3 * np.count_nonzero(~M & G) + np.count_nonzero(M & ~G)
    return 1.3 * tp / den if den else 0.0


def outline(P, G, dG, bf_tol, band):
    """BF within bf_tol px and trimap IoU within band px (the definitions of review_eval.boundary_scores)."""
    bP = contour(P)
    bG = dG == 0
    if bP.any() and bG.any():
        prec = float((dG[bP] <= bf_tol).mean())
        rec = float((dist_to(bP)[bG] <= bf_tol).mean())
        bf = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    else:
        bf = 1.0 if bP.any() == bG.any() else 0.0
    b = dG <= band
    u = ((P | G) & b).sum()
    return bf, float(((P & G) & b).sum() / u) if u else 1.0


def most_confident(model, ds1k, sub, id_, scores, shape):
    d = data.run_dir(model, ds1k, sub)
    if id_ not in scores:
        return None
    k = int(np.argmax(scores[id_])) + 1
    m = data.read_png(d / f"{id_}_{k}.png")
    return cv2.resize((m > 0).astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0


def binary(model, ds, sub, id_):
    p = data.run_dir(model, ds, sub) / f"{id_}.png"
    return data.read_png(p) > 127 if p.exists() else None


def one(id_, model, ds, scores):
    G = data.load_gt(ds, id_).astype(bool)
    if not G.any():
        return None
    H, W = G.shape
    s = max(H, W) / 1024.0
    dG = dist_to(contour(G))
    sod = data.read_png(data.run_dir(model, ds, "sod") / f"{id_}.png")
    if sod.shape != G.shape:
        sod = cv2.resize(sod, (W, H), interpolation=cv2.INTER_LINEAR)
    maps = {"sod": levels(sod) >= 128,
            "sam1k": most_confident(model, ds + data.HR_SUFFIX, "sam_mask_zoom", id_, scores["sam1k"], G.shape),
            "hq1k": most_confident(model, ds + data.HR_SUFFIX, "sam_mask_zoom_hq", id_, scores["hq1k"], G.shape),
            "native": binary(model, ds, "stitch_gauss", id_),
            "native_hq": binary(model, ds, "stitch_gauss_hq", id_),
            "vote_native": binary(model, ds, "gc_full_crops", id_),
            "vote_1k": binary(model, ds, "gc_full_global", id_)}
    rec = {"id": id_}
    for k, M in maps.items():
        if M is None:
            continue
        assert M.shape == G.shape, (ds, id_, k, M.shape, G.shape)
        bf_r, ti_r = outline(M, G, dG, 3 * s, 5 * s)
        bf_a, ti_a = outline(M, G, dG, 3, 5)
        rec[k] = {"F": f_beta(M, G), "bf_rel": bf_r, "tiou_rel": ti_r, "bf_abs": bf_a, "tiou_abs": ti_a}
    if "native" in rec:
        rec["oracle_F"] = max(rec["sod"]["F"], rec["native"]["F"])
    return rec


def load_scores(model, ds1k, sub):
    f = data.run_dir(model, ds1k, sub) / "scores.json"
    return json.loads(f.read_text()) if f.exists() else {}


def boot(a, b, n=2000, seed=0):
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(SETS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for model in args.models:
        for ds in SETS[model]:
            scores = {"sam1k": load_scores(model, ds + data.HR_SUFFIX, "sam_mask_zoom"),
                      "hq1k": load_scores(model, ds + data.HR_SUFFIX, "sam_mask_zoom_hq")}
            ids = data.list_ids(ds)[:args.limit]
            with Pool(args.workers) as pool:
                recs = [r for r in pool.imap(partial(one, model=model, ds=ds, scores=scores), ids, chunksize=4) if r]
            row = {"n_images": len(recs)}
            for k in MAPS:
                have = [r[k] for r in recs if k in r]
                if have:
                    row[k] = {"n": len(have), **{m: float(np.mean([h[m] for h in have])) for m in have[0]}}
            o = [r for r in recs if "oracle_F" in r]
            if o:
                row["oracle_F"] = float(np.mean([r["oracle_F"] for r in o]))
                row["oracle_sod_F"] = float(np.mean([r["sod"]["F"] for r in o]))
            row["diff"] = {}
            for a, b in PAIRS:
                both = [r for r in recs if a in r and b in r]
                if len(both) >= 20:
                    row["diff"][f"{a}-{b}"] = {"n": len(both), **{m: boot([r[a][m] for r in both], [r[b][m] for r in both])
                                                                  for m in ("F", "bf_rel", "tiou_rel", "bf_abs", "tiou_abs")}}
            res[f"{model} {ds}"] = row
            print(model, ds, json.dumps({k: (round(v["bf_rel"], 3), round(v["tiou_rel"], 3), round(v["F"], 3), v["n"])
                                         for k, v in row.items() if isinstance(v, dict) and "bf_rel" in v}), flush=True)
            (OUT / "hr_native_outline.json").write_text(json.dumps(res, indent=1))
    print("HR_NATIVE_DONE", flush=True)


if __name__ == "__main__":
    main()
