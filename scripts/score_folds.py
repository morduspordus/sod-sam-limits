"""F^max of the Samba models retrained on one half of DUTS-TR (round-5 experiment 1) on the five benchmarks.

Maps: <root>/fold<F>/<DATASET>/Mamba/<id>.png (Samba's test code, min-max normalized, image size). Every benchmark
image must have a map. Writes results/dec9c/oof/fold_models.json {"A": {ds: Fmax}, "B": {...}}.

  python scripts/score_folds.py --root ~/samba/preds_oof --workers 4
"""
import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2

from sodsam import data, metrics

OUT = Path(__file__).resolve().parents[1] / "results" / "dec9c" / "oof"


def _one(id_, ds, directory):
    p = Path(directory) / f"{id_}.png"
    if not p.exists():
        raise FileNotFoundError(p)
    pred = data.read_png(p)
    gt = data.load_gt(ds, id_)
    if pred.shape != gt.shape:
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
    return metrics.image_scores(pred, gt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    with Pool(args.workers) as pool:
        for f in ("A", "B"):
            res[f] = {}
            for ds in data.EVAL_DATASETS:
                d = Path(args.root).expanduser() / f"fold{f}" / ds / "Mamba"
                per = list(pool.imap(partial(_one, ds=ds, directory=d), data.list_ids(ds), chunksize=16))
                res[f][ds] = float(metrics.aggregate(per)["Fmax"])
                print(f"fold {f} {ds} F^max {res[f][ds]:.4f} ({len(per)} images)", flush=True)
    (OUT / "fold_models.json").write_text(json.dumps(res, indent=1))
    print("SCORE_FOLDS_DONE")


if __name__ == "__main__":
    main()
