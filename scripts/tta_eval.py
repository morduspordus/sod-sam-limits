"""Test-time augmentation and model-ensemble baselines for the size of the vote's gain (Dec 9 reviews, TVC).

For each benchmark, the per-pixel mean of several soft maps (each resized to the image), scored like any SOD
map (F^max, MAE, S, E of sodsam.metrics):
  tta_flip   the SOD map and its flipped-input variant        (output/<sod>/.., <sod>_tta_flip/..)
  tta_all    the SOD map and all of its TTA variants          (+ <sod>_tta_s384, <sod>_tta_s512)
  ens_<m>    the SOD map and the map of another SOD model m   (--ensemble m ...)
Writes results/tta_eval_<sod>.json.

  python -I scripts/tta_eval.py --sod-model samba --ensemble vstpp vscode mdsam --workers 8
"""
import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

from sodsam import data, metrics

RES = Path(__file__).resolve().parents[1] / "results"


def _image(id_, ds, combos):
    gt = data.load_gt(ds, id_)
    h, w = gt.shape
    cache = {}

    def load(model):
        if model not in cache:
            m = data.read_png(data.run_dir(model, ds, "sod") / f"{id_}.png").astype(np.float64)
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            cache[model] = m
        return cache[model]
    return {name: metrics.image_scores(np.round(np.mean([load(m) for m in models], 0)).astype(np.uint8), gt)
            for name, models in combos.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", required=True)
    ap.add_argument("--datasets", nargs="+", default=data.EVAL_DATASETS)
    ap.add_argument("--variants", nargs="+", default=["flip", "s384", "s512"])
    ap.add_argument("--ensemble", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    s = args.sod_model
    res = {}
    for ds in args.datasets:
        combos = {"sod": [s]}
        tta = [f"{s}_tta_{v}" for v in args.variants if data.run_dir(f"{s}_tta_{v}", ds, "sod").exists()]
        if f"{s}_tta_flip" in tta:
            combos["tta_flip"] = [s, f"{s}_tta_flip"]
        if len(tta) > 1:
            combos["tta_all"] = [s] + tta
        for m in args.ensemble:
            combos[f"ens_{m}"] = [s, m]
        with Pool(args.workers) as pool:
            per = pool.map(partial(_image, ds=ds, combos=combos), data.list_ids(ds), chunksize=16)
        res[ds] = {name: {k: float(v) for k, v in metrics.aggregate([p[name] for p in per]).items()
                          if np.isscalar(v)} for name in combos}
        res[ds]["_combos"] = combos
        print(ds, {name: round(r["Fmax"], 4) for name, r in res[ds].items() if name != "_combos"}, flush=True)
    (RES / f"tta_eval_{s}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
