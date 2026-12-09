"""How good is SAM's outline when it is prompted with the ground truth itself? (Dec 9 reviews, IJCV)

--write-gt: writes the GT masks as the maps of a pseudo SOD model "gt" (output/gt/<ds>/sod/<id>.png, 0/255), so
that run_sam.py --sod-model gt --prompt mask_zoom --save-probs prompts SAM 2.1 exactly as the paper prompts it
with an SOD map (zoom-in crop, the 0..255 map as mask logits).
Default: scores SAM's outputs for that prompt against the GT with the boundary measures of Table 5 (trimap IoU
in a 5 px band, boundary F with a 3 px tolerance) and region IoU:
  conf        SAM's most confident mask
  oracle      the one of SAM's three masks with the highest IoU with the GT (per image)
  pmean_t128  the mean of SAM's three probability maps at 1/2
  pmean_best  the same at the absolute threshold of review2.THRESHOLDS best on these images (optimistic)
Also the dataset F^max of the mean probability map. Images with an empty GT are skipped (no prompt).

  python -I scripts/sam_gt_ceiling.py --write-gt --datasets DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS
  python -I scripts/sam_gt_ceiling.py --datasets DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS --workers 8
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

from review2 import THRESHOLDS, bscores, iou
from review_eval import contour, dist_to
from sodsam import data, metrics, pipeline

OUT = Path(__file__).resolve().parents[1] / "results" / "sam_gt_ceiling"


def _image(id_, ds):
    G = data.load_gt(ds, id_).astype(bool)
    if not G.any():
        return None
    inp = pipeline.load_inputs("gt", ds, _image.prompt, id_, _image.scores)
    dG = dist_to(contour(G))
    sam = [m.astype(bool) for m in inp["sam"]]
    pmean = np.round(np.mean([p.astype(np.float64) for p in inp["probs"]], axis=0)).astype(np.uint8)
    k_conf = int(np.argmax(inp["scores"]))
    k_orc = int(np.argmax([iou(m, G) for m in sam]))
    return {"id": id_, "conf": bscores(sam[k_conf], G, dG), "oracle": bscores(sam[k_orc], G, dG),
            "pmean": {t: bscores(pmean >= t, G, dG) for t in THRESHOLDS},
            "f_curve": metrics.f_curve(pmean, G).astype(np.float32)}


def _init(scores, prompt):
    _image.scores = scores
    _image.prompt = prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=data.EVAL_DATASETS)
    ap.add_argument("--write-gt", action="store_true")
    ap.add_argument("--prompt", default="mask_zoom",
                    help="SAM prompt of run_sam.py with three masks and --save-probs (mask_zoom, mask_zoom_binary, box_mask)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.write_gt:
        for ds in args.datasets:
            n = 0
            for id_ in data.list_ids(ds):
                G = data.load_gt(ds, id_)
                if G.any():            # an empty GT gives no prompt; run_sam.py would still run, the scores skip it
                    n += 1
                data.write_png(data.run_dir("gt", ds, "sod") / f"{id_}.png", G.astype(np.uint8) * 255)
            print(f"gt {ds}: {len(data.list_ids(ds))} maps ({n} non-empty)", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for ds in args.datasets:
        scores = pipeline.load_scores("gt", ds, args.prompt)
        with Pool(args.workers, initializer=_init, initargs=(scores, args.prompt)) as pool:
            recs = [r for r in pool.map(partial(_image, ds=ds), data.list_ids(ds), chunksize=16) if r]
        mean = lambda key, meas, t=None: float(np.mean([(r[key][t] if t is not None else r[key])[meas] for r in recs]))
        out = {"n": len(recs)}
        for meas in ("tiou5", "bf", "iou"):
            best_t = max(THRESHOLDS, key=lambda t: mean("pmean", meas, t))
            out[meas] = {"conf": mean("conf", meas), "oracle": mean("oracle", meas),
                         "pmean_t128": mean("pmean", meas, 128), "pmean_best": mean("pmean", meas, best_t),
                         "pmean_best_thr": best_t}
        out["pmean_Fmax"] = float(np.mean([r["f_curve"] for r in recs], axis=0).max())
        res[ds] = out
        print(ds, json.dumps(out), flush=True)
    name = "summary.json" if args.prompt == "mask_zoom" else f"summary_{args.prompt}.json"
    (OUT / name).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
