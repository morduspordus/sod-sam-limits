"""Boundary measures (supp. Table "Boundary measures") for SOD models without a fusion head.

Maps: the SOD map, SAM's most confident mask (zoom-in prompt), and the paper's graph cut (gc_zoom).
Same measures and threshold choice as scripts/review_eval.py --report: each map is binarized at its
F^max threshold (nearest of THRESHOLDS); BF with a 3-pixel tolerance and trimap IoU in a 5-pixel band
around the ground-truth contour, averaged over images with a non-empty ground truth.

  python scripts/boundary_extra.py --sod-models mdsam vscode vstpp --workers 14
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
from tqdm import tqdm

from review_eval import THRESHOLDS, _scores, contour, dist_to
from sodsam import data, metrics, pipeline

OUT = Path(__file__).resolve().parents[1] / "results" / "boundary_extra.json"


def _image(id_, sod_model, ds, prompt):
    inp = pipeline.load_inputs(sod_model, ds, prompt, id_, _image.scores)
    gt = inp["gt"]
    dG = dist_to(contour(gt))
    sam = [m.astype(bool) for m in inp["sam"]]
    maps = {"sod": inp["sod"],
            "sam_conf": sam[int(np.argmax(inp["scores"]))].astype(np.uint8) * 255,
            "gc": data.read_png(data.run_dir(sod_model, ds, "gc_zoom") / f"{id_}.png")}
    for k, m in maps.items():
        if m.shape != gt.shape:
            raise ValueError(f"{ds}/{id_} {k}: {m.shape} vs GT {gt.shape}")
    return {"gt_empty": not gt.any(), "maps": {k: _scores(m, gt, dG) for k, m in maps.items()}}


def _init(scores):
    _image.scores = scores


def summarize(recs):
    res = {}
    for k in recs[0]["maps"]:
        sc = [r["maps"][k] for r in recs]
        m = metrics.aggregate(sc)
        istar = int(np.argmax(np.mean([s["f_curve"] for s in sc], axis=0)))
        t = min(THRESHOLDS, key=lambda t: abs(t - (255 - istar)))
        nonempty = [s["bnd"][t] for s, r in zip(sc, recs) if not r["gt_empty"]]
        res[k] = {"Fmax": float(m["Fmax"]), "thr": t, "n": len(recs),
                  "bf": float(np.mean([s["bf"] for s in nonempty])),
                  "tiou5": float(np.mean([s["tiou5"] for s in nonempty]))}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-models", nargs="+", required=True)
    ap.add_argument("--prompt", default="mask_zoom")
    ap.add_argument("--datasets", nargs="+", default=data.EVAL_DATASETS)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    for s in args.sod_models:
        for ds in args.datasets:
            ids = data.list_ids(ds)
            scores = pipeline.load_scores(s, ds, args.prompt)
            f = partial(_image, sod_model=s, ds=ds, prompt=args.prompt)
            with Pool(args.workers, initializer=_init, initargs=(scores,)) as pool:
                recs = list(tqdm(pool.imap(f, ids, chunksize=4), total=len(ids), desc=f"{s} {ds}"))
            out.setdefault(s, {})[ds] = summarize(recs)
            print(s, ds, json.dumps(out[s][ds]), flush=True)
            OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
