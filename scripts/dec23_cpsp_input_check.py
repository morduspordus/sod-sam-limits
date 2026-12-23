"""Dec 23: does the retrained CascadePSP improve on its own input? Per dataset, F^max of
  map      the Samba map (soft)
  input    CascadePSP's coarse input, the Samba map max-normalized and thresholded at 127/255 (the soft map where that
           mask is empty, as scripts/dec23_cpsp_train.py infers), scored like any map (F^max over thresholds)
  output   the refined map of each given run
If a run beats its input but not the soft map, its loss is the binarization of its input, not a failed training.

  python -I scripts/dec23_cpsp_input_check.py --runs cpsp_ft_oof_s0 --workers 30
"""
import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from sodsam import data, metrics

ROOT = Path(__file__).resolve().parents[1]
SETS = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS", "HRSOD-TE-1k", "UHRSD-TE-1k"]


def _image(id_, ds, runs):
    gt = data.load_gt(ds, id_)
    sod = data.read_png(data.run_dir("samba", ds, "sod") / f"{id_}.png")
    inp = sod if sod.max() == 0 else (((255.0 * sod / sod.max()) >= 127).astype(np.uint8) * 255)
    out = [metrics.f_curve(sod, gt), metrics.f_curve(inp, gt)]
    out += [metrics.f_curve(data.read_png(data.run_dir(r, ds, "sod") / f"{id_}.png"), gt) for r in runs]
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    res = {}
    with Pool(args.workers) as pool:
        for ds in SETS:
            C = np.stack(pool.map(partial(_image, ds=ds, runs=args.runs), data.list_ids(ds), chunksize=16))
            F = C.mean(0).max(-1)
            res[ds] = {"map": float(F[0]), "input": float(F[1]), **{r: float(F[2 + k]) for k, r in enumerate(args.runs)}}
            print(ds, " ".join(f"{k} {v:.4f}" for k, v in res[ds].items()), flush=True)
    od = ROOT / "results" / "dec23_cpsp"
    od.mkdir(parents=True, exist_ok=True)
    (od / "input_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
