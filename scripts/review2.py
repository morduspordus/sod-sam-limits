"""Analyses requested by the Dec 8 reviews (TPAMI / IJCV / TVC), on cached maps only (no GPU).

Per image of a dataset, for one SOD model and the zoom-in prompt:
  boundary   trimap IoU (5 px band around the GT contour), boundary F (3 px tolerance) and region IoU of
             the SOD map and the fusion head at each threshold of THRESHOLDS, and of the binary maps
             (SAM's most confident mask, the graph cut, the rule "SOD mask or >= 2 SAM masks")
  oracle     (benchmarks only) the one-candidate oracle: per image, the best (per-image F at the dataset
             threshold) of the SOD map binarized at its dataset F^max threshold and SAM's three masks.
             Its gain over the SOD mask is split by the distance to the GT contour (<= 3, (3, 5], (5, 10],
             > 10 px) exactly as gain_pixel.py splits the gain of the fusions. Also stored: the SOD error
             type (error_types.classify, SOD map at half its maximum), the chosen candidate, its IoU with
             the SOD mask and its area ratio, the best IoU of a SAM mask with the GT, and the area ratios of
             SAM's three masks.
Report (--report): tables for the paper and the supplement.

  python -I scripts/review2.py --sod-model samba --workers 10
  python -I scripts/review2.py --sod-model samba --report
"""
import argparse
import json
import pickle
import sys
from collections import defaultdict
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import numpy as np
from tqdm import tqdm

from error_types import classify
from review_eval import binarize, boundary_scores, contour, dist_to, levels
from sodsam import data, metrics, pipeline

OUT = Path(__file__).resolve().parents[1] / "results" / "review2"
THRESHOLDS = (32, 64, 96, 128, 160, 192, 208, 221, 232, 243, 250)
BANDS = (3, 5, 10)                          # px; the last bin is > 10 px
SOFT = ("sod", "head")
PROB = ("sam_p1", "sam_pmean")          # SAM probability maps, absolute thresholds
BINARY = ("sam_conf", "gc", "rule_major")


def f_beta(M, G):
    tp = np.count_nonzero(M & G)
    den = 1.3 * tp + 0.3 * np.count_nonzero(~M & G) + np.count_nonzero(M & ~G)
    return 1.3 * tp / den if den else 0.0


def iou(a, b):
    u = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / u if u else 1.0


def bscores(P, G, dG):
    b = boundary_scores(P, G, dG)
    return {"bf": b["bf"], "bf_p": b["bf_p"], "bf_r": b["bf_r"], "tiou5": b["tiou5"], "iou": iou(P, G)}


def _curve(id_, sod_model, ds):
    gt = data.load_gt(ds, id_)
    return metrics.f_curve(data.read_png(data.run_dir(sod_model, ds, "sod") / f"{id_}.png"), gt)


def _image(id_, sod_model, ds, prompt, thr, bench, extra=(), head_mean=False):
    """extra: (name, model) pairs of further soft maps (data.OUT_ROOT/<model>/<ds>/sod/<id>.png), scored as the head
    where they exist; head_mean: also the pixel mean of the head maps <sod>_hz, <sod>_hz_s1 and <sod>_hz_s2."""
    inp = pipeline.load_inputs(sod_model, ds, prompt, id_, _image.scores)
    G = inp["gt"].astype(bool)
    rec = {"id": id_, "gt_empty": not G.any()}
    if not G.any():
        return rec
    dG = dist_to(contour(G))
    sod = inp["sod"]
    sam = [m.astype(bool) for m in inp["sam"]]
    S5 = binarize(sod)
    maps = {"sod": sod}
    hp = data.OUT_ROOT / f"{sod_model}_hz" / ds / "sod" / f"{id_}.png"
    if hp.exists():
        maps["head"] = data.read_png(hp)
    soft_keys = set(SOFT)
    for name, model in extra:
        p = data.OUT_ROOT / model / ds / "sod" / f"{id_}.png"
        if p.exists():
            maps[name] = data.read_png(p)
            soft_keys.add(name)
    if head_mean:
        hps = [data.OUT_ROOT / f"{sod_model}_hz{s}" / ds / "sod" / f"{id_}.png" for s in ("", "_s1", "_s2")]
        if all(p.exists() for p in hps):
            maps["head_mean"] = np.round(np.mean([data.read_png(p).astype(np.float64) for p in hps],
                                                 axis=0)).astype(np.uint8)
            soft_keys.add("head_mean")
    k_conf = int(np.argmax(inp["scores"]))
    if bench:
        maps["sam_conf"] = sam[k_conf]
        gcp = data.run_dir(sod_model, ds, "gc_zoom") / f"{id_}.png"
        if gcp.exists():
            maps["gc"] = data.read_png(gcp) > 0
        maps["rule_major"] = S5 | (np.sum(sam, axis=0) >= 2)
    probs = inp["probs"]      # also on the tuning sets, where their thresholds are chosen
    if probs is not None:     # SAM's probability maps (0..255 = 0..1), thresholded on their absolute scale
        maps["sam_p1"] = probs[k_conf]
        maps["sam_pmean"] = np.round(np.mean([p.astype(np.float64) for p in probs], axis=0)).astype(np.uint8)
    bnd = {}
    for k, m in maps.items():
        if k in soft_keys:
            x = levels(m)
            ts = THRESHOLDS + ((thr,) if k == "sod" and thr not in THRESHOLDS else ())   # + the exact F^max thr
            bnd[k] = {t: bscores(x >= t, G, dG) for t in ts}
        elif k in PROB:
            bnd[k] = {t: bscores(m >= t, G, dG) for t in THRESHOLDS}
        else:
            bnd[k] = bscores(m, G, dG)
    rec["bnd"] = bnd
    rec["cat"] = classify(S5, G)[0]
    if not bench:
        return rec
    # one-candidate oracle at the dataset threshold of the SOD map
    St = levels(sod) >= thr
    cands = [St] + sam
    fs = [f_beta(c, G) for c in cands]
    i = int(np.argmax(fs))                                  # ties go to the SOD mask
    R = cands[i]
    d_in = cv2.distanceTransform(G.astype(np.uint8), cv2.DIST_L2, 5)
    d_out = cv2.distanceTransform((~G).astype(np.uint8), cv2.DIST_L2, 5)
    dist = np.where(G, d_in, d_out)
    den = 1.3 * np.count_nonzero(St & G) + 0.3 * np.count_nonzero(~St & G) + np.count_nonzero(St & ~G)
    w_loss = np.where(St, 1.0, 0.3) * (St ^ G) / den if den else np.zeros(G.shape)
    gain, loss, band_orc, lo = [], [], [], -1.0
    for e in BANDS + (np.inf,):
        b = (dist > lo) & (dist <= e)
        lo = e
        gain.append(0.5 * ((f_beta(np.where(b, R, St), G) - fs[0]) + (fs[i] - f_beta(np.where(b, St, R), G))))
        loss.append(float(w_loss[b].sum()))
        # band-restricted oracle: the labels of the best SAM mask inside this band only, the SOD mask elsewhere
        band_orc.append(max([0.0] + [f_beta(np.where(b, c, St), G) - fs[0] for c in sam]))
    areas = sorted(int(m.sum()) for m in sam)
    rec["oracle"] = {"f_sod": fs[0], "f_orc": fs[i], "pick": i, "gain_band": gain, "loss_band": loss,
                     "band_oracle": band_orc,
                     "iou_pick_sod": iou(R, St), "area_ratio_pick_sod": float(R.sum()) / max(St.sum(), 1),
                     "best_sam_iou_gt": max(iou(m, G) for m in sam),
                     "sam_ratios": [areas[1] / max(areas[0], 1), areas[2] / max(areas[1], 1)]}
    return rec


def _init(scores):
    _image.scores = scores


def run(args):
    out_dir = OUT / args.out_tag if args.out_tag else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    extra = tuple(tuple(e.split("=", 1)) for e in args.extra)
    for ds in args.datasets:
        bench = ds in data.EVAL_DATASETS or args.hr
        ids = data.list_ids(ds)
        scores = pipeline.load_scores(args.sod_model, ds, args.prompt)
        with Pool(args.workers, initializer=_init, initargs=(scores,)) as pool:
            curves = pool.map(partial(_curve, sod_model=args.sod_model, ds=ds), ids, chunksize=16)
            thr = 255 - int(np.argmax(np.mean(curves, axis=0)))
            f = partial(_image, sod_model=args.sod_model, ds=ds, prompt=args.prompt, thr=thr, bench=bench,
                        extra=extra, head_mean=args.head_mean)
            recs = list(tqdm(pool.imap(f, ids, chunksize=8), total=len(ids), desc=f"{args.sod_model} {ds}"))
        with open(out_dir / f"{args.sod_model}_{ds}.pkl", "wb") as fh:
            pickle.dump({"thr": thr, "records": recs}, fh)
        print(f"{args.sod_model} {ds}: {len(recs)} images, SOD F^max threshold {thr}", flush=True)


# ---------------------------------------------------------------- report
def load(sod_model, ds):
    with open(OUT / f"{sod_model}_{ds}.pkl", "rb") as fh:
        return pickle.load(fh)


def mean_measure(recs, key, t=None, measure="tiou5"):
    v = [(r["bnd"][key][t] if t is not None else r["bnd"][key])[measure] for r in recs
         if not r["gt_empty"] and key in r["bnd"]]
    return float(np.mean(v)) if v else float("nan")


def nearest(t):
    return min(THRESHOLDS, key=lambda x: abs(x - t))


def report(args):
    res = {}
    m = args.sod_model
    tune = [r for ds in data.TUNE_DATASETS for r in load(m, ds)["records"]]
    # thresholds chosen on the tuning images, per map and measure
    chosen = {k: {meas: max(THRESHOLDS, key=lambda t: mean_measure(tune, k, t, meas))
                  for meas in ("tiou5", "bf", "iou")} for k in SOFT + PROB if any(k in r.get("bnd", {}) for r in tune)}
    res["thr_tuned"] = chosen
    print(f"== {m}: thresholds chosen on {'+'.join(data.TUNE_DATASETS)}: {chosen}")
    for ds in data.EVAL_DATASETS:
        d = load(m, ds)
        recs = d["records"]
        ne = [r for r in recs if not r["gt_empty"]]
        out = {"thr_fmax_sod": d["thr"], "n": len(recs)}
        # boundary measures
        rows = {}
        for k in SOFT + PROB:
            if k not in ne[0]["bnd"] or k not in chosen:
                continue
            rows[k] = {}
            for meas in ("tiou5", "bf", "iou"):
                rows[k][meas] = {"t128": mean_measure(ne, k, 128, meas),
                                 "tuned": mean_measure(ne, k, chosen[k][meas], meas),
                                 "best_on_test": max(mean_measure(ne, k, t, meas) for t in THRESHOLDS)}
            if k == "sod":                     # at the exact F^max threshold (scored per image in run())
                for meas in ("tiou5", "bf", "iou"):
                    rows[k][meas]["fmax_thr"] = mean_measure(ne, k, d["thr"], meas)
        for k in BINARY:
            rows[k] = {meas: {"binary": mean_measure(ne, k, None, meas)} for meas in ("tiou5", "bf", "iou")}
        out["boundary"] = rows
        # one-candidate oracle by distance band and by SOD error type
        orc = [r["oracle"] for r in ne]
        n_all = len(recs)
        gain = np.sum([o["gain_band"] for o in orc], 0) / n_all
        loss = np.sum([o["loss_band"] for o in orc], 0) / n_all
        total = sum(o["f_orc"] - o["f_sod"] for o in orc) / n_all
        bo = np.sum([o["band_oracle"] for o in orc], 0) / n_all
        out["oracle_band"] = {"gain": gain.tolist(), "loss": loss.tolist(), "gain_share": (gain / gain.sum()).tolist(),
                              "gain_total": total, "loss_share": (loss / loss.sum()).tolist(),
                              "recovered": (gain / np.maximum(loss, 1e-12)).tolist(),
                              "band_oracle_gain": bo.tolist(),
                              "band_oracle_recovered": (bo / np.maximum(loss, 1e-12)).tolist()}
        g = np.array([o["f_orc"] - o["f_sod"] for o in orc])
        out["oracle_margin"] = {"share_gain_from_gt_0.1": float(g[g > 0.1].sum() / max(g.sum(), 1e-12)),
                                "share_images_switch": float(np.mean([o["pick"] > 0 for o in orc])),
                                "share_images_gt_0.02": float(np.mean(g > 0.02)),
                                "share_images_gt_0.1": float(np.mean(g > 0.1))}
        # by SOD error type (paper's taxonomy): loss of the SOD mask at the threshold, oracle recovery
        groups = {"boundary": ("boundary",), "part/whole": ("part_of_gt", "whole_of_gt"),
                  "extent": ("under_extent", "over_extent"), "other object": ("other_object",),
                  "mixed": ("mixed",)}
        by = {}
        L = sum(1 - o["f_sod"] for o in orc) + (len(recs) - len(ne))      # an empty GT counts as F = 0
        Gt = sum(o["f_orc"] - o["f_sod"] for o in orc)
        for gname, cats in groups.items():
            sel = [(r, r["oracle"]) for r in ne if r["cat"] in cats]
            if not sel:
                continue
            lg = sum(1 - o["f_sod"] for _, o in sel)
            gg = sum(o["f_orc"] - o["f_sod"] for _, o in sel)
            by[gname] = {"n": len(sel), "loss_share": lg / L, "gain_share": gg / max(Gt, 1e-12),
                         "recovered": gg / max(lg, 1e-12),
                         "sam_iou85": float(np.mean([o["best_sam_iou_gt"] >= 0.85 for _, o in sel])),
                         "pick_sam": float(np.mean([o["pick"] > 0 for _, o in sel]))}
        out["oracle_by_type"] = by
        out["oracle_recovered_all"] = Gt / max(L, 1e-12)
        # SAM's nesting: distribution of the area ratios
        rat = np.array([o["sam_ratios"] for o in orc], float)
        out["sam_ratio"] = {f"q{q}": np.percentile(rat, q, axis=0).tolist() for q in (25, 50, 75, 90)}
        out["sam_ratio"]["share_ge2"] = (rat >= 2).mean(0).tolist()
        out["sam_ratio"]["share_any_ge2"] = float((rat >= 2).any(1).mean())
        res[ds] = out
        b = rows
        print(f"-- {ds}  (SOD F^max thr {d['thr']})")
        for k in ("sod", "head", "sam_p1", "sam_pmean"):
            if k in b:
                print(f"  {k:10s} tIoU5 t128 {b[k]['tiou5']['t128']:.3f} tuned {b[k]['tiou5']['tuned']:.3f}"
                      + (f" fmax {b[k]['tiou5']['fmax_thr']:.3f}" if 'fmax_thr' in b[k]['tiou5'] else "")
                      + f" | BF t128 {b[k]['bf']['t128']:.3f} tuned {b[k]['bf']['tuned']:.3f}"
                      + (f" fmax {b[k]['bf']['fmax_thr']:.3f}" if 'fmax_thr' in b[k]['bf'] else ""))
        for k in BINARY:
            print(f"  {k:10s} tIoU5 {b[k]['tiou5']['binary']:.3f} | BF {b[k]['bf']['binary']:.3f} | "
                  f"IoU {b[k]['iou']['binary']:.3f}")
        ob = out["oracle_band"]
        print(f"  band-restricted oracle recovers {np.round(ob['band_oracle_recovered'], 2)}; oracle gain {ob['gain_total']:.4f}; gain share by band {np.round(ob['gain_share'], 2)}; "
              f"loss share {np.round(ob['loss_share'], 2)}; recovered {np.round(ob['recovered'], 2)}")
        print(f"  oracle margin {json.dumps({k: round(v, 3) for k, v in out['oracle_margin'].items()})}")
        print(f"  oracle recovers {out['oracle_recovered_all']:.0%} of the loss; by type: "
              + "; ".join(f"{k} n={v['n']} loss {v['loss_share']:.0%} gain {v['gain_share']:.0%} "
                          f"rec {v['recovered']:.0%} SAM>=.85 {v['sam_iou85']:.0%}" for k, v in by.items()))
        print(f"  SAM area ratios (mid/small, large/mid): median {np.round(out['sam_ratio']['q50'], 2)} "
              f"q75 {np.round(out['sam_ratio']['q75'], 2)} q90 {np.round(out['sam_ratio']['q90'], 2)} "
              f">=2 {np.round(out['sam_ratio']['share_ge2'], 2)} any {out['sam_ratio']['share_any_ge2']:.2f}")
    (OUT / f"report_{m}.json").write_text(json.dumps(res, indent=1, default=float))


def hr_report(models_sets):
    """High-resolution summary (results/review2/hr_summary.json): per model and test set, the outline of the SOD map
    at 1/2 and at its exact F^max threshold and of SAM's most confident mask, the SOD mask's loss share within 3 px
    of the contour, and the share of it that the one-candidate oracle and the band oracle recover."""
    out = {}
    for m, sets in models_sets:
        for ds in sets:
            d = load(m, ds)
            ne = [r for r in d["records"] if not r["gt_empty"]]
            mm = lambda k, t, q: float(np.mean([(r["bnd"][k][t] if t is not None else r["bnd"][k])[q] for r in ne]))
            orc = [r["oracle"] for r in ne]
            g = np.sum([o["gain_band"] for o in orc], 0)
            loss = np.sum([o["loss_band"] for o in orc], 0)
            bo = np.sum([o["band_oracle"] for o in orc], 0)
            out[f"{m} {ds}"] = {"sod5": (mm("sod", 128, "tiou5"), mm("sod", 128, "bf")),
                                "sodF": (mm("sod", d["thr"], "tiou5"), mm("sod", d["thr"], "bf")),
                                "sam": (mm("sam_conf", None, "tiou5"), mm("sam_conf", None, "bf")),
                                "loss": [float(loss[0] / loss.sum()), float((loss[1] + loss[2]) / loss.sum()),
                                         float(loss[3] / loss.sum())],
                                "rec": [float(g[0] / loss[0]), float((g[1] + g[2]) / (loss[1] + loss[2])),
                                        float(g[3] / loss[3])],
                                "band_rec": [float(bo[0] / loss[0]), float((bo[1] + bo[2]) / (loss[1] + loss[2])),
                                             float(bo[3] / loss[3])]}
            v = out[f"{m} {ds}"]
            print(f"{m:8s} {ds:12s} SOD@.5 {v['sod5'][0]:.3f}/{v['sod5'][1]:.3f} SOD@F {v['sodF'][0]:.3f}/{v['sodF'][1]:.3f} "
                  f"SAM {v['sam'][0]:.3f}/{v['sam'][1]:.3f} loss<=3 {v['loss'][0]:.2f} rec {v['rec'][0]:.2f} "
                  f"band rec {v['band_rec'][0]:.2f}", flush=True)
    (OUT / "hr_summary.json").write_text(json.dumps(out, indent=1))


HR_SETS = [("birefnet", ["DIS-TE1-1k", "DIS-TE2-1k", "DIS-TE3-1k", "DIS-TE4-1k", "HRSOD-TE-1k", "UHRSD-TE-1k"]),
           ("isnet", ["DIS-TE1-1k", "DIS-TE2-1k", "DIS-TE3-1k", "DIS-TE4-1k"]),
           ("pgnet", ["HRSOD-TE-1k", "UHRSD-TE-1k"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", required=False)
    ap.add_argument("--prompt", default="mask_zoom")
    ap.add_argument("--datasets", nargs="+", default=data.EVAL_DATASETS + data.TUNE_DATASETS)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--out-tag", default="", help="run: write the records to results/review2/<tag>/ (not the paper's)")
    ap.add_argument("--extra", nargs="*", default=[], help="run: further soft maps name=model (scored as the head)")
    ap.add_argument("--head-mean", action="store_true", help="run: also the mean map of the three head runs")
    ap.add_argument("--hr", action="store_true", help="treat the datasets as test sets (high-resolution -1k copies)")
    ap.add_argument("--hr-report", action="store_true", help="write results/review2/hr_summary.json (HR_SETS)")
    args = ap.parse_args()
    if args.hr_report:
        hr_report(HR_SETS)
    elif not args.sod_model:
        ap.error("--sod-model is required")
    else:
        report(args) if args.report else run(args)


if __name__ == "__main__":
    main()
