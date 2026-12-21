"""Dec 20 CVIU review questions 1 and 2: the vote restricted to a band around the SOD mask's contour (tune2.py --band) and
the vote tuned for the boundary F-measure (tune2.py --objective bf), against the paper's vote and the SOD map.

Per benchmark image (all images; an empty ground truth scores a zero F curve, as sodsam.metrics), for the SOD map, the
paper's vote (fusion2.fuse2 with the paper's tune2 json) and each variant NAME=<tune2 json> (its "band" flag passed to
fuse2): the F curve, and for the binary votes the trimap IoU (5 px) and BF (3 px) of review2.bscores, averaged over the
images with a non-empty ground truth exactly as Table 5. Paired bootstrap over images (2000 resamples, one rng(0) over
the five benchmarks in order, as dec18_box_eval.py) of F^max, BF and trimap IoU: variant - paper vote, variant - SOD map.

Checks (asserted): the paper's vote reproduces the stored maps output/<sod>/<ds>/gc_zoom pixel for pixel on every image,
F^max of the SOD map and the vote reproduce results/dec18_headroom/headroom.json to 1e-9, and the vote's trimap IoU and
BF reproduce the stored review2 records (results/review2/<sod>_<ds>.pkl, key "gc") to 1e-9.

  python -I scripts/dec20_vote_variants.py --sod-model samba --variant band=<json> bf=<json> --workers 32
"""
import argparse
import json
import pickle
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from review2 import bscores
from review_eval import contour, dist_to
from sodsam import data, metrics, pipeline
from sodsam.fusion2 import fuse2, prepare

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "dec20_vote_variants"
PROMPT = "mask_zoom"


def _image(id_, ds, sod_model, runs, scores):
    """F curves (sod, then one per run) and the trimap IoU / BF of each run's binary map; runs[0] is the paper's vote."""
    inp = pipeline.load_inputs(sod_model, ds, PROMPT, id_, scores)
    G = inp["gt"].astype(bool)
    x = prepare(inp)
    curves, bnd, same = [metrics.f_curve(inp["sod"], G)], [], None
    dG = dist_to(contour(G)) if G.any() else None
    for j, (name, model, params, band) in enumerate(runs):
        m = fuse2(x, *model, params, band)
        assert set(np.unique(m)) <= {0, 255}, (name, id_)
        if j == 0:
            same = bool(np.array_equal(m, data.read_png(data.run_dir(sod_model, ds, "gc_zoom") / f"{id_}.png")))
        curves.append(metrics.f_curve(m, G))
        b = bscores(m > 0, G, dG) if G.any() else None
        bnd.append([b["tiou5"], b["bf"]] if b else [np.nan, np.nan])
    return np.asarray(curves), np.asarray(bnd), G.any(), same


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", required=True)
    ap.add_argument("--variant", nargs="+", required=True, help="NAME=<tune2 json>")
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=None, help="first N ids per benchmark (smoke test, no checks)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    m = args.sod_model
    P = json.loads((ROOT / "results" / "tune2" / f"{m}_MSOD+MSRA-B1K+MSRA-B4K_{PROMPT}_linear_paper_binary_all.json").read_text())
    runs = [("paper", tuple(P["model"]), P["params"], bool(P.get("band", False)))]
    for v in args.variant:
        name, path = v.split("=", 1)
        r = json.loads(Path(path).read_text())
        assert r["prompt"] == PROMPT and r["args"]["sod_model"] == m and r["args"]["tune_half"] == "all", path
        assert r["args"]["datasets"] == ["MSOD", "MSRA-B1K", "MSRA-B4K"] and r["args"].get("limit") is None, path
        runs.append((name, tuple(r["model"]), r["params"], bool(r.get("band", False))))
    for n, model, params, band in runs:
        print(f"{n:8s} {model} band={band} {json.dumps(params)}", flush=True)
    names = [n for n, *_ in runs]
    ref = json.loads((ROOT / "results" / "dec18_headroom" / "headroom.json").read_text())[m]
    rng = np.random.default_rng(0)
    out = {"sod_model": m, "runs": {n: {"model": mo, "params": p, "band": b} for n, mo, p, b in runs}, "datasets": {}}
    with Pool(args.workers) as pool:
        for ds in data.EVAL_DATASETS:
            ids = data.list_ids(ds)[:args.limit]
            scores = pipeline.load_scores(m, ds, PROMPT)
            res = pool.map(partial(_image, ds=ds, sod_model=m, runs=runs, scores=scores), ids, chunksize=8)
            C = np.stack([r[0] for r in res])                 # n x (1 + runs) x 256
            B = np.stack([r[1] for r in res])                 # n x runs x 2 (tiou5, bf), nan for an empty GT
            ne = np.array([r[2] for r in res])
            n = len(ids)
            f = C.mean(0).max(-1)
            bm = np.nanmean(B[ne], axis=0)                     # runs x 2
            if args.limit is None:
                assert all(r[3] for r in res), f"{ds}: the paper's vote does not reproduce the stored gc_zoom maps"
                assert abs(f[0] - ref[ds]["sod"]) < 1e-9 and abs(f[1] - ref[ds]["vote"]) < 1e-9, (ds, f[:2], ref[ds])
                recs = pickle.load(open(ROOT / "results" / "review2" / f"{m}_{ds}.pkl", "rb"))["records"]
                rv = np.array([[r["bnd"]["gc"]["tiou5"], r["bnd"]["gc"]["bf"]] for r in recs if not r["gt_empty"]])
                assert np.allclose(rv.mean(0), bm[0], atol=1e-9, rtol=0), (ds, rv.mean(0), bm[0])
            idx = rng.integers(0, n, size=(args.b, n))
            fb = np.stack([C[ix].mean(0).max(-1) for ix in idx])                         # b x (1 + runs)
            bb = np.stack([np.nanmean(B[ix][ne[ix]], axis=0) for ix in idx])             # b x runs x 2
            rec = {"n": n, "Fmax": {"sod": float(f[0]), **{nm: float(f[j + 1]) for j, nm in enumerate(names)}},
                   "tiou5": {nm: float(bm[j, 0]) for j, nm in enumerate(names)},
                   "bf": {nm: float(bm[j, 1]) for j, nm in enumerate(names)}, "diff": {}}
            for j, nm in enumerate(names[1:], start=1):
                for key, a, b in ((f"{nm}-sod Fmax", fb[:, j + 1], fb[:, 0]), (f"{nm}-paper Fmax", fb[:, j + 1], fb[:, 1]),
                                  (f"{nm}-paper tiou5", bb[:, j, 0], bb[:, 0, 0]), (f"{nm}-paper bf", bb[:, j, 1], bb[:, 0, 1])):
                    d = a - b
                    point = {"Fmax": lambda: (f[j + 1] - (f[0] if "sod" in key else f[1])),
                             "tiou5": lambda: bm[j, 0] - bm[0, 0], "bf": lambda: bm[j, 1] - bm[0, 1]}[key.split()[-1]]()
                    rec["diff"][key] = {"diff": float(point), "ci": ci(d)}
            out["datasets"][ds] = rec
            print(f"{m} {ds} n={n} F^max " + " ".join(f"{k} {v:.4f}" for k, v in rec["Fmax"].items())
                  + " | tIoU5 " + " ".join(f"{k} {v:.3f}" for k, v in rec["tiou5"].items())
                  + " | BF " + " ".join(f"{k} {v:.3f}" for k, v in rec["bf"].items()), flush=True)
            for k, v in rec["diff"].items():
                s = " *" if v["ci"][0] > 0 or v["ci"][1] < 0 else ""
                print(f"   {k:22s} {v['diff']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]{s}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / (f"{m}.json" if args.limit is None else f"{m}_lim{args.limit}.json")
    p.write_text(json.dumps(out, indent=1))
    print(("checks passed (gc_zoom maps, headroom.json, review2 records)" if args.limit is None else "smoke: no checks"),
          "\nwrote", p, flush=True)


if __name__ == "__main__":
    main()
