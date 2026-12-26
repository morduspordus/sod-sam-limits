"""Dec 26 (reviews dec26 items 1, 2, 4): the main table's rows under the SOD field's usual measures, at validation
thresholds, and with both prompts.

Rows per SOD model (selfreformer, samba), on the five benchmarks:
  sod       the SOD map (soft)
  crf       dense CRF of the SOD map with the setting tuned on MSOD + MSRA-B1K + MSRA-B4K (Table 1's, crf_params_*.json;
            computed here as scripts/dec16_crf_search.py computes it, sodsam/dense_crf.py)
  sam, sam_p2       SAM's most confident mask (binary), the paper's prompt (sam_mask_zoom) and the box prompt
                    (sam_mask_zoom_logit_box), the mask of the largest score in its scores.json
  vote, vote_p2     the tuned vote (binary), gc_zoom and gc_p2 (the vote retuned on the box prompt's masks, Dec 18 params,
                    maps written by jobs/dec26/votep2.sbatch)
  head, head_p2     the fusion head (soft), three runs each: <sod>_hz, _hz_s1, _hz_s2 and <sod>_hzp2_s0-2
Binarized twins (Dec 26, review dec26 r1 M4): every soft row with validation thresholds (sod, crf, head, head_p2)
also as <row>bin, each run's map binarized at its validation threshold (binarize(), so that its F equals the soft curve
there, asserted per image), so that binary outputs meet the threshold-free measures alongside a binarized SOD map; the
pairs <row> - sodbin compare every output binarized.
Per image: the F curve (beta^2 = 0.3, metrics.f_curve), weighted F (PySODMetrics WeightedFmeasure, beta^2 = 1), the
E-measure curve over 256 thresholds (PySODMetrics Emeasure; mean E = its mean, max E its maximum, adaptive E as
metrics.e_measure), S_alpha and MAE (metrics). Dataset values: F^max (max of the image-mean curve), F at the validation
threshold (Ftune), and the image means of the others. A run of several seeds is the mean of the runs' dataset values;
its paired differences use the per-image mean over the runs.

Validation thresholds (Ftune): every soft map's threshold is the curve index that maximizes its mean F over the pooled
validation images MSOD + MSRA-B1K (the head's epoch-selection images, never a benchmark), as
dec24_heldout_holm.tune_thresholds. Binary maps score the same at any threshold. Our head's three runs wrote their maps
of MSOD and MSRA-B1K when they were trained (output/<sod>_hz*/MSOD, uploaded from the local output; md5 equal to the
cluster's samba_hz_tune and to the cluster's benchmark maps of these runs).

Paired 95% bootstrap intervals over images (2000 resamples, rng 0) of each row minus the SOD map, and of the P2 rows
minus the paper prompt's rows, for F^max, Ftune, wF, mean E, max E, S_alpha and MAE.

Checks (asserted): F^max of sod, vote and the head runs equal the stored values (results of dec18_boxprompt eval for
sod and the votes and SAM masks of both prompts, 1e-9; the heads' results json, 1e-6: results/heads/<sod>_hz*.json for
the original runs, and for the box-prompt heads the json of their re-evaluation, jobs/dec26/evalonly.sbatch, which wrote
the maps scored here; <ref-dir>/heads/<tag>.json).

  python scripts/dec24_thur_run.py scripts/dec26_measures.py --ref-dir <up/dec26> --workers 8 [--limit 40]
"""
import argparse
import json
import os
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# the cluster's sam2 venv has no PySODMetrics: a copy of the local 1.4.2 package (pure Python) in ~/sodsam/pylib_sodm
_SODM = os.path.expanduser("~/sodsam/pylib_sodm")
if os.path.isdir(_SODM):
    sys.path.append(_SODM)
import numpy as np
from py_sod_metrics import Emeasure, WeightedFmeasure

from sodsam import data, metrics
from sodsam.dense_crf import dense_crf

BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
VAL = ["MSOD", "MSRA-B1K"]
SODS = ["selfreformer", "samba"]
MEAS = ["Fmax", "Ftune", "wF", "Emean", "Emax", "Eadp", "S", "MAE"]
B = 2000


def runs_of(sm):
    """row -> (kind, [(bench tag, val tag)]) ; val tag None: no validation maps (binary rows need none)."""
    return {
        "sod": ("soft", [(sm, sm)]),
        "crf": ("crf", [(sm, sm)]),
        "sam": ("conf", [("sam_mask_zoom", None)]),
        "sam_p2": ("conf", [("sam_mask_zoom_logit_box", None)]),
        "vote": ("binary", [("gc_zoom", None)]),
        "vote_p2": ("binary", [("gc_p2", None)]),
        "head": ("soft", [(t, t) for t in (f"{sm}_hz", f"{sm}_hz_s1", f"{sm}_hz_s2")]),
        "head_p2": ("soft", [(f"{sm}_hzp2_s{s}", f"{sm}_hzp2_s{s}") for s in range(3)]),
    }


CRF = {}          # sod model -> dense_crf kwargs


def read_map(sm, ds, id_, kind, tag, img=None):
    if kind == "soft":
        return data.read_png(data.run_dir(tag, ds, "sod") / f"{id_}.png") if tag != sm else \
            data.read_png(data.run_dir(sm, ds, "sod") / f"{id_}.png")
    if kind == "binary":
        return data.read_png(data.run_dir(sm, ds, tag) / f"{id_}.png")
    if kind == "crf":
        sod = data.read_png(data.run_dir(sm, ds, "sod") / f"{id_}.png")
        return dense_crf(img if img is not None else data.load_image(ds, id_), sod, **CRF[sm])
    raise ValueError(kind)


def stats(pred, gt):
    g255 = gt.astype(np.uint8) * 255
    em = Emeasure()
    em.step(pred=pred, gt=g255)
    ec = np.asarray(em.get_results()["em"]["curve"], np.float64)
    wf = WeightedFmeasure()
    wf.step(pred=pred, gt=g255)
    return {"curve": metrics.f_curve(pred, gt), "wF": float(wf.get_results()["wfm"]), "Emean": float(ec.mean()),
            "Emax": float(ec.max()), "Eadp": float(metrics.e_measure(pred, gt)), "S": float(metrics.s_measure(pred, gt)),
            "MAE": float(metrics.mae(pred, gt))}


def binarize(pred, idx):
    """the map as metrics.f_curve thresholds it at curve index idx: min-max normalized, times 255, truncated to uint8,
    pixels >= 255 - idx; returned as a 0/255 uint8 mask, so that its F equals the soft map's curve at idx"""
    x = (metrics._minmax(pred) * 255).astype(np.uint8)
    return (x >= 255 - idx).astype(np.uint8) * 255


def _image(id_, sm, ds, scores, thr):
    gt = data.load_gt(ds, id_)
    img = data.load_image(ds, id_)
    out = {}
    for row, (kind, runs) in runs_of(sm).items():
        for j, (tag, _) in enumerate(runs):
            key = (row, j)
            if kind == "conf":
                k = int(np.argmax(scores[tag][id_])) + 1
                pred = (data.read_png(data.run_dir(sm, ds, tag) / f"{id_}_{k}.png") > 0).astype(np.uint8) * 255
            else:
                pred = read_map(sm, ds, id_, kind, tag, img)
            assert pred.shape == gt.shape, (sm, ds, id_, row, tag, pred.shape, gt.shape)
            out[key] = stats(pred, gt)
            if key in thr:          # Dec 26 (review dec26 r1 M4): the soft map binarized at its validation threshold
                out[(row + "bin", j)] = s = stats(binarize(pred, thr[key][0]), gt)
                assert abs(s["curve"][128] - out[key]["curve"][thr[key][0]]) < 1e-12, (sm, ds, id_, row, j)
    return out


def rows_all(sm, thr):
    """runs_of plus, for every soft row whose runs all have validation thresholds, its binarized twin <row>bin"""
    rows = dict(runs_of(sm))
    for row, (kind, runs) in runs_of(sm).items():
        if kind in ("soft", "crf") and all((row, j) in thr for j in range(len(runs))):
            rows[row + "bin"] = ("binof", runs)
    return rows


def _val_curve(id_, sm, ds, kind, tag):
    gt = data.load_gt(ds, id_)
    return metrics.f_curve(read_map(sm, ds, id_, kind, tag), gt)


def val_threshold(pool, sm, kind, tag, limit):
    curves = []
    for ds in VAL:
        ids = data.list_ids(ds)[:limit]
        curves += pool.map(partial(_val_curve, sm=sm, ds=ds, kind=kind, tag=tag), ids, chunksize=8)
    c = np.mean(curves, axis=0)
    return int(np.argmax(c)), float(c.max()), len(curves)


def boot(a, b, rng_idx):
    d = np.asarray(a, float) - np.asarray(b, float)
    bs = d[rng_idx].mean(1)
    return [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def boot_fmax(ca, cb, rng_idx):
    obs = ca.mean(0).max() - cb.mean(0).max()
    bs = [ca[i].mean(0).max() - cb[i].mean(0).max() for i in rng_idx]
    return [float(obs), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", required=True, help="crf_params_<sod>*.json, eval_<sod>_box.json (dec18) and the "
                                                     "heads' stored jsons")
    ap.add_argument("--sod-models", nargs="+", default=SODS)
    ap.add_argument("--datasets", nargs="+", default=BENCH)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="smoke: images per dataset (checks skipped)")
    ap.add_argument("--out", default="results/dec26_measures/measures.json")
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    ref = Path(args.ref_dir)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    res = {"b": B, "models": {}}
    for sm in args.sod_models:          # before the pool forks, so that its workers see them
        CRF[sm] = json.loads((ref / f"crf_params_{sm}_MSOD+MSRA-B1K+MSRA-B4K.json").read_text())["crf_params"]
    with Pool(args.workers) as pool:
        for sm in args.sod_models:
            box = json.loads((ref / f"eval_{sm}_box.json").read_text())["datasets"]
            rows = runs_of(sm)
            # validation thresholds of every soft run that has validation maps
            thr = {}
            for row, (kind, runs) in rows.items():
                if kind in ("soft", "crf"):
                    for j, (tag, vtag) in enumerate(runs):
                        if vtag is not None:
                            thr[(row, j)] = val_threshold(pool, sm, kind, vtag, args.limit)
                            print(sm, row, j, vtag, "threshold", thr[(row, j)], flush=True)
            mres = {"thresholds": {f"{r}_{j}": v for (r, j), v in thr.items()}, "crf_params": CRF[sm], "datasets": {}}
            for ds in args.datasets:
                ids = data.list_ids(ds)[:args.limit]
                scores = {t: json.loads((data.run_dir(sm, ds, t) / "scores.json").read_text())
                          for t in ("sam_mask_zoom", "sam_mask_zoom_logit_box")}
                recs = pool.map(partial(_image, sm=sm, ds=ds, scores=scores, thr=thr), ids, chunksize=4)
                n = len(recs)
                rng = np.random.default_rng(0)
                idx = rng.integers(0, n, (B, n))
                per = {}          # row -> dict of per-image arrays (mean over runs) and run-level dataset values
                for row, (kind, runs) in rows_all(sm, thr).items():
                    R = len(runs)
                    cur = [np.stack([r[(row, j)]["curve"] for r in recs]) for j in range(R)]
                    v = {"Fmax_runs": [float(c.mean(0).max()) for c in cur]}
                    if kind in ("binary", "conf", "binof"):
                        ft = [c[:, 128] for c in cur]          # binary: the same F at every threshold >= 1
                    elif all((row, j) in thr for j in range(R)):
                        ft = [c[:, thr[(row, j)][0]] for j, c in enumerate(cur)]
                    else:
                        ft = None
                    v["Ftune_runs"] = [float(f.mean()) for f in ft] if ft is not None else None
                    pi = {"curve": np.mean(cur, axis=0), "Ftune": np.mean(ft, axis=0) if ft is not None else None}
                    for m in ("wF", "Emean", "Emax", "Eadp", "S", "MAE"):
                        a = np.array([[r[(row, j)][m] for r in recs] for j in range(R)])
                        v[m] = float(a.mean())
                        pi[m] = a.mean(0)
                    v["Fmax"] = float(np.mean(v["Fmax_runs"]))
                    v["Ftune"] = float(np.mean(v["Ftune_runs"])) if ft is not None else None
                    per[row] = (v, pi)
                dres = {"n": n, "rows": {r: per[r][0] for r in per}, "diff": {}}
                pairs = [(r, "sod") for r in per if r != "sod"] + [("sam_p2", "sam"), ("vote_p2", "vote"),
                                                                    ("head_p2", "head"), ("head_p2", "vote_p2"),
                                                                    ("head", "vote"), ("vote_p2", "sam_p2")]
                # every output binarized: against the SOD map binarized at its validation threshold
                pairs += [(r, "sodbin") for r in ("crfbin", "sam", "sam_p2", "vote", "vote_p2", "headbin", "head_p2bin")
                          if r in per and "sodbin" in per]
                for a, b in pairs:
                    pa, pb = per[a][1], per[b][1]
                    dd = {"Fmax": boot_fmax(pa["curve"], pb["curve"], idx)}
                    if pa["Ftune"] is not None and pb["Ftune"] is not None:
                        dd["Ftune"] = boot(pa["Ftune"], pb["Ftune"], idx)
                    for m in ("wF", "Emean", "Emax", "Eadp", "S", "MAE"):
                        dd[m] = boot(pa[m], pb[m], idx)
                    dres["diff"][f"{a}-{b}"] = dd
                if args.limit is None:          # reproduction checks
                    st = box[ds]["Fmax"]
                    for row, key, tol in (("sod", "sod", 1e-9), ("vote", "vote_paper", 1e-9), ("vote_p2", "vote_P2", 1e-9),
                                          ("sam", "conf_paper", 1e-9), ("sam_p2", "conf_P2", 1e-9)):
                        if key in st:
                            got = dres["rows"][row]["Fmax"]
                            assert abs(got - st[key]) < tol, (sm, ds, row, got, st[key])
                            dres.setdefault("checked", []).append(row)
                    for row in ("head", "head_p2"):
                        for j, (tag, _) in enumerate(rows[row][1]):
                            f = ref / "heads" / f"{tag}.json"
                            if f.exists():
                                want = json.loads(f.read_text())["test"][ds]["Fmax"]
                                got = dres["rows"][row]["Fmax_runs"][j]
                                assert abs(got - want) < 1e-6, (sm, ds, tag, got, want)
                                dres.setdefault("checked", []).append(tag)
                mres["datasets"][ds] = dres
                print(sm, ds, n, {r: {m: (round(per[r][0][m], 4) if per[r][0][m] is not None else None)
                                      for m in MEAS} for r in per}, "checked", dres.get("checked"), flush=True)
                res["models"][sm] = mres
                out_p.write_text(json.dumps(res, indent=1))
    print("MEASURES_DONE", flush=True)


if __name__ == "__main__":
    main()
