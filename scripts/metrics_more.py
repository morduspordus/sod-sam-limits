"""Round-5 reviews, experiment 3: the main tables (Tables 1 and 2) under measures that do not favour precision.

Rows per SOD model: the SOD map, SAM's most confident mask (zoom-in prompt), the tuned vote (gc_zoom), and the
fusion head (<sod>_hz, _hz_s1, _hz_s2: per-image values averaged over the three seeds).
Measures per image, then averaged over the benchmark:
  wF      weighted F-measure (Margolin et al. 2014), PySODMetrics' WeightedFmeasure (beta^2 = 1), threshold-free
  F1max   F^max with beta^2 = 1 (the curve of metrics.f_curve with beta^2 = 1, max over the 256 thresholds of the
          image-averaged curve)
  F1@1/2  F with beta^2 = 1 of the map thresholded at one half (levels() >= 128; binary maps as they are)
  BF      boundary F-measure (3 px) of that binary mask, review_eval.boundary_scores
Empty-GT images count as in PySODMetrics for wF and F1 (they score 0 when anything is predicted); BF is averaged
over the images with a non-empty GT. Paired bootstrap (2000 image resamples; F1max with the curve resampled)
for vote - sod and head - sod. Output results/dec9c/metrics_more.json.

  python scripts/metrics_more.py --workers 8
"""
import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from py_sod_metrics import WeightedFmeasure

from review_eval import boundary_scores, contour, dist_to, levels
from sodsam import data, metrics

OUT = Path(__file__).resolve().parents[1] / "results" / "dec9c"
HEAD_SEEDS = ("_hz", "_hz_s1", "_hz_s2")


def f1_curve(pred, gt):
    """metrics.f_curve with beta^2 = 1 (same normalization, thresholds and conventions)."""
    x = (metrics._minmax(pred) * 255).astype(np.uint8)
    t = np.bincount(x[gt], minlength=256)[::-1].cumsum()
    n = t + np.bincount(x[~gt], minlength=256)[::-1].cumsum()
    n[n == 0] = 1
    p = t / n
    r = t / max(np.count_nonzero(gt), 1)
    num = 2 * p * r
    return num / np.where(num == 0, 1, p + r)


def f1(M, G):
    tp = np.count_nonzero(M & G)
    den = 2 * tp + np.count_nonzero(~M & G) + np.count_nonzero(M & ~G)
    return 2 * tp / den if den else 0.0


def wf(pred, gt):
    h = WeightedFmeasure()
    h.step(pred=pred, gt=(gt * 255).astype(np.uint8))
    return float(h.get_results()["wfm"])


def scores_of(pred, G, dG, binary):
    M = pred > 127 if binary else levels(pred) >= 128
    out = {"wF": wf(pred, G), "F1@1/2": f1(M, G), "curve": f1_curve(pred, G)}
    if G.any():
        out["BF"] = boundary_scores(M, G, dG)["bf"]
    return out


def one(id_, sod_model, ds, scores):
    G = data.load_gt(ds, id_).astype(bool)
    dG = dist_to(contour(G)) if G.any() else None
    rec = {}
    sod = data.read_png(data.run_dir(sod_model, ds, "sod") / f"{id_}.png")
    rec["sod"] = scores_of(sod, G, dG, False)
    k = int(np.argmax(scores[id_])) + 1
    sam = (data.read_png(data.run_dir(sod_model, ds, "sam_mask_zoom") / f"{id_}_{k}.png") > 0).astype(np.uint8) * 255
    rec["sam_conf"] = scores_of(sam, G, dG, True)
    rec["vote"] = scores_of(data.read_png(data.run_dir(sod_model, ds, "gc_zoom") / f"{id_}.png"), G, dG, True)
    heads = [scores_of(data.read_png(data.run_dir(sod_model + s, ds, "sod") / f"{id_}.png"), G, dG, False)
             for s in HEAD_SEEDS]
    rec["head"] = {m: (np.mean([h[m] for h in heads], axis=0) if m in heads[0] else None) for m in heads[0]}
    return rec


def boot_diff(a, b, n=2000, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def boot_fmax(ca, cb, n=2000, seed=0):
    ca, cb = np.asarray(ca), np.asarray(cb)
    rng = np.random.default_rng(seed)
    obs = ca.mean(0).max() - cb.mean(0).max()
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(ca), len(ca))
        bs.append(ca[i].mean(0).max() - cb[i].mean(0).max())
    return [float(obs), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-models", nargs="+", default=["samba", "selfreformer"])
    ap.add_argument("--datasets", nargs="+", default=data.EVAL_DATASETS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for sm in args.sod_models:
        for ds in args.datasets:
            sc = json.loads((data.run_dir(sm, ds, "sam_mask_zoom") / "scores.json").read_text())
            ids = data.list_ids(ds)[:args.limit]
            with Pool(args.workers) as pool:
                recs = list(pool.imap(partial(one, sod_model=sm, ds=ds, scores=sc), ids, chunksize=8))
            row = {}
            for k in ("sod", "sam_conf", "vote", "head"):
                row[k] = {"wF": float(np.mean([r[k]["wF"] for r in recs])),
                          "F1max": float(np.mean([r[k]["curve"] for r in recs], axis=0).max()),
                          "F1@1/2": float(np.mean([r[k]["F1@1/2"] for r in recs])),
                          "BF": float(np.mean([r[k]["BF"] for r in recs if r[k].get("BF") is not None]))}
            row["diff"] = {}
            for k in ("vote", "head", "sam_conf"):
                ne = [r for r in recs if r["sod"].get("BF") is not None]
                row["diff"][f"{k}-sod"] = {
                    "wF": boot_diff([r[k]["wF"] for r in recs], [r["sod"]["wF"] for r in recs]),
                    "F1@1/2": boot_diff([r[k]["F1@1/2"] for r in recs], [r["sod"]["F1@1/2"] for r in recs]),
                    "BF": boot_diff([r[k]["BF"] for r in ne], [r["sod"]["BF"] for r in ne]),
                    "F1max": boot_fmax([r[k]["curve"] for r in recs], [r["sod"]["curve"] for r in recs])}
            res[f"{sm} {ds}"] = row
            print(sm, ds, {k: {m: round(v, 4) for m, v in row[k].items()} for k in ("sod", "sam_conf", "vote", "head")},
                  flush=True)
            (OUT / "metrics_more.json").write_text(json.dumps(res, indent=1))
    print("METRICS_MORE_DONE")


if __name__ == "__main__":
    main()
