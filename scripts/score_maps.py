"""Score saved maps (<OUT_ROOT>/<model>/<dataset>/<sub>/<id>.png) with the paper's metrics (F^max, MAE, S, E).

  SODSAM_OUT=~/sodsam/output_rb4k python -I scripts/score_maps.py --model samba --sub ranker --out results/x.json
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


def _image(id_, model, ds, sub):
    gt = data.load_gt(ds, id_)
    m = data.read_png(data.run_dir(model, ds, sub) / f"{id_}.png")
    if m.shape != gt.shape:
        m = cv2.resize(m, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
    return metrics.image_scores(m, gt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sub", default="sod")
    ap.add_argument("--datasets", nargs="+", default=data.EVAL_DATASETS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = {}
    with Pool(args.workers) as pool:
        for ds in args.datasets:
            per = pool.map(partial(_image, model=args.model, ds=ds, sub=args.sub), data.list_ids(ds), chunksize=16)
            res[ds] = {k: float(v) for k, v in metrics.aggregate(per).items() if np.isscalar(v)}
            print(args.model, args.sub, ds, {k: round(v, 4) for k, v in res[ds].items()}, flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
