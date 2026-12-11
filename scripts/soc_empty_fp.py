"""False positives of the frozen SOC pipeline on the 600 SOC-Val images without a salient object (Dec 10 reviews,
TPAMI minor 21), with the checks that the maps reproduce the paper's SOC run.

Per SOD model (samba, selfreformer) and method (SOD map, SAM's most confident mask, tuned vote, fusion head of
the first run), per empty image:
  fp_half   fraction of the image with map >= 128 (the raw map at one half; vote and SAM mask are 0/255)
  fp_fmax   fraction marked by the binarization that F^max_beta uses: the map min-max normalized per image
            (metrics._minmax), at the threshold of the mean F curve's maximum on the 600 salient SOC-Val images
            (SOD map and head; for the binary maps this equals fp_half)
  any / gt1 the image has any positive pixel / more than 1% positive (at each binarization)
  mae_raw   mean of map / 255 (the MAE against the empty mask without normalization)
  mae_eval  the evaluator's MAE (metrics.mae, min-max normalized), as the paper's MAE column would score it
Paired bootstrap over images (2000 resamples, rng 0) of method - SOD map in fp area.

Checks (written to the json, asserted where exact):
  1. F^max on the 600 salient images from the stored maps equals results/eval_<m>_soc.json (sod, sam_conf, vote)
     and results/head/<m>_hz_soc.json (head)  [checks this script's scoring and the stored maps]
  2. the head re-run in soc_empty_gpu.sbatch (tag <m>_hz_socempty) scores SOC-Val as the paper's run
  3. SOC-ValChk (40 salient images re-run through the whole pipeline in the same jobs as SOC-Empty) reproduces
     the stored SOC-Val maps: SOD map, SAM masks, vote, head  [checks the fresh path that made the SOC-Empty maps]

  python scripts/socempty_run.py scripts/soc_empty_fp.py --workers 8
"""
import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from sodsam import data, metrics, pipeline

RES = Path(__file__).resolve().parents[1] / "results"
VOTE = "v2:results/tune2/{m}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json"
PROMPT = "mask_zoom"


def maps(m, ds, id_, scores):
    """uint8 maps of the four methods for one image (vote and head read from the stored maps)."""
    inp = pipeline.load_inputs(m, ds, PROMPT, id_, scores)
    return {"sod": inp["sod"],
            "sam_conf": pipeline.method_output("sam_conf", inp, None),
            "vote": data.read_png(data.run_dir(m, ds, "gc_zoom") / f"{id_}.png"),
            "head": data.read_png(data.run_dir(head_tag(m, ds), ds, "sod") / f"{id_}.png")}, inp["gt"]


def head_tag(m, ds):
    # the paper's SOC run wrote SOC-Val's head maps under <m>_hz_soc; the new run writes SOC-Empty/SOC-ValChk
    return f"{m}_hz_soc" if ds == "SOC-Val" else f"{m}_hz_socempty"


def _curve(id_, m, ds):
    mp, gt = maps(m, ds, id_, _curve.scores)
    return {k: metrics.f_curve(v, gt) for k, v in mp.items()}


def _fp(id_, m, thr):
    mp, gt = maps(m, "SOC-Empty", id_, _curve.scores)
    assert not gt.any()
    out = {}
    for k, v in mp.items():
        if k in ("vote", "sam_conf"):
            assert set(np.unique(v)) <= {0, 255}, (k, id_)
        x = (metrics._minmax(v) * 255).astype(np.uint8)       # exactly as metrics.f_curve bins the map
        half = v >= 128
        fm = x >= thr[k]
        out[k] = {"fp_half": float(half.mean()), "fp_fmax": float(fm.mean()),
                  "any_half": bool(half.any()), "any_fmax": bool(fm.any()),
                  "gt1_half": bool(half.mean() > 0.01), "gt1_fmax": bool(fm.mean() > 0.01),
                  "mae_raw": float((v / 255.0).mean()), "mae_eval": float(metrics.mae(v, gt)),
                  "max": int(v.max())}
    return id_, out


def _cmp(id_, m):
    """SOC-ValChk (fresh) against SOC-Val (stored)."""
    r = {}
    for k in ("sod", "gc_zoom"):
        a = data.read_png(data.run_dir(m, "SOC-ValChk", k) / f"{id_}.png").astype(int)
        b = data.read_png(data.run_dir(m, "SOC-Val", k) / f"{id_}.png").astype(int)
        r[k] = (int(np.abs(a - b).max()), float((a != b).mean()))
    a = np.stack([data.read_png(data.run_dir(m, "SOC-ValChk", f"sam_{PROMPT}") / f"{id_}_{j}.png") > 0 for j in (1, 2, 3)])
    b = np.stack([data.read_png(data.run_dir(m, "SOC-Val", f"sam_{PROMPT}") / f"{id_}_{j}.png") > 0 for j in (1, 2, 3)])
    r["sam"] = (int((a != b).any()), float((a != b).mean()))
    a = data.read_png(data.run_dir(f"{m}_hz_socempty", "SOC-ValChk", "sod") / f"{id_}.png").astype(int)
    b = data.read_png(data.run_dir(f"{m}_hz_soc", "SOC-Val", "sod") / f"{id_}.png").astype(int)
    r["head"] = (int(np.abs(a - b).max()), float((a != b).mean()))
    return r


def _init(scores):
    _curve.scores = scores


def boot(a, b, n=2000, seed=0):
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return {"diff": float(d.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["samba", "selfreformer"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="smoke: only this many images per set")
    ap.add_argument("--out", default=str(RES / "soc_empty" / "soc_empty_fp.json"))
    args = ap.parse_args()
    lim = (lambda ids: ids[:args.limit]) if args.limit else (lambda ids: ids)
    res = {}
    for m in args.models:
        r = res[m] = {}
        val_ids, emp_ids, chk_ids = (lim(data.list_ids(d)) for d in ("SOC-Val", "SOC-Empty", "SOC-ValChk"))
        # 1. F curves on the salient images: thresholds, and F^max against the paper's SOC jsons
        with Pool(args.workers, initializer=_init, initargs=(pipeline.load_scores(m, "SOC-Val", PROMPT),)) as pool:
            cs = pool.map(partial(_curve, m=m, ds="SOC-Val"), val_ids, chunksize=8)
        mean = {k: np.mean([c[k] for c in cs], axis=0) for k in cs[0]}
        fmax = {k: float(v.max()) for k, v in mean.items()}
        thr = {k: max(1, 255 - int(np.argmax(v))) for k, v in mean.items()}   # >= 1: never every pixel
        ev = json.loads((RES / f"eval_{m}_soc.json").read_text())["datasets"]["SOC-Val"]
        hd = json.loads((RES / "head" / f"{m}_hz_soc.json").read_text())["test"]["SOC-Val"]
        ref = {"sod": ev["sod"]["Fmax"], "sam_conf": ev["sam_conf"]["Fmax"],
               "vote": ev[VOTE.format(m=m)]["Fmax"], "head": hd["Fmax"]}
        r["check1_fmax_salient"] = {k: [fmax[k], ref[k]] for k in fmax}
        if not args.limit:
            for k in fmax:
                assert abs(fmax[k] - ref[k]) < 1e-6, (m, k, fmax[k], ref[k])
        rerun = json.loads((RES / "head" / f"{m}_hz_socempty.json").read_text())["test"]["SOC-Val"]["Fmax"]
        r["check2_head_rerun_soc_val"] = [rerun, hd["Fmax"]]
        assert abs(rerun - hd["Fmax"]) < 2e-3, (m, rerun, hd["Fmax"])
        r["thresholds_fmax"] = thr
        # 3. the fresh pipeline on 40 salient images against the stored maps
        with Pool(args.workers) as pool:
            cmp = pool.map(partial(_cmp, m=m), chk_ids)
        r["check3_valchk"] = {k: {"max_abs_diff": max(c[k][0] for c in cmp),
                                  "mean_frac_pixels_differing": float(np.mean([c[k][1] for c in cmp])),
                                  "images_differing": int(sum(c[k][0] > 0 for c in cmp))} for k in cmp[0]}
        # the false positives on the empty images
        with Pool(args.workers, initializer=_init, initargs=(pipeline.load_scores(m, "SOC-Empty", PROMPT),)) as pool:
            per = dict(pool.map(partial(_fp, m=m, thr=thr), emp_ids, chunksize=8))
        ids = sorted(per)
        summ = {}
        for k in ("sod", "sam_conf", "vote", "head"):
            v = [per[i][k] for i in ids]
            summ[k] = {q: float(np.mean([x[q] for x in v])) for q in v[0]}
        r["n_empty"] = len(ids)
        r["summary"] = summ
        b = {}
        for q in ("fp_half", "fp_fmax"):
            s = [per[i]["sod"][q] for i in ids]
            for k in ("sam_conf", "vote", "head"):
                b[f"{k}-sod/{q}"] = boot([per[i][k][q] for i in ids], s)
        for q in ("mae_raw", "mae_eval"):
            s = [per[i]["sod"][q] for i in ids]
            for k in ("vote", "head"):
                b[f"{k}-sod/{q}"] = boot([per[i][k][q] for i in ids], s)
        r["bootstrap"] = b
        r["per_image"] = per
        print(m, json.dumps({k: r[k] for k in r if k != "per_image"}, indent=1), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("wrote", args.out, "SOC_EMPTY_FP_DONE", flush=True)


if __name__ == "__main__":
    main()
