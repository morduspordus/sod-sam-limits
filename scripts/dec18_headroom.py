"""Headroom view of the vote's gain (Dec 18 CVIU review, M3): the share of the oracle's gain that the vote captures.

For each SOD model with stored maps (output/<sod>/<ds>/{sod, sam_mask_zoom, gc_zoom}), per image the F curves of the
SOD map, SAM's three zoom-in masks, and the tuned vote. The oracle picks per image, with the ground truth, the best
of the SOD map and SAM's three masks (as scripts/oracle.py, oracle_all). Reported per benchmark: F^max of the SOD map,
the vote, and the oracle, the vote's share of the oracle's gain (vote - SOD) / (oracle - SOD), and the vote's gain as a
share of the SOD map's loss 1 - F^max. Images with an empty ground truth count (F = 0), as in sodsam.metrics.

  python -I scripts/dec18_headroom.py --workers 4 --out results/dec18_headroom/headroom.json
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
MODELS = ("selfreformer", "samba", "mdsam", "vscode", "vstpp", "u2net", "u2netp")


def _image(id_, sod_model, ds):
    gt = data.load_gt(ds, id_)
    sod = data.read_png(data.run_dir(sod_model, ds, "sod") / f"{id_}.png")
    sam_dir = data.run_dir(sod_model, ds, "sam_mask_zoom")
    sams = [(data.read_png(sam_dir / f"{id_}_{k}.png") > 0).astype(np.uint8) * 255 for k in (1, 2, 3)]
    vote = data.read_png(data.run_dir(sod_model, ds, "gc_zoom") / f"{id_}.png")
    cs = [metrics.f_curve(c, gt) for c in [sod] + sams]
    best = [float(c.max()) for c in cs]
    return {"sod": cs[0], "oracle_all": cs[int(np.argmax(best))], "vote": metrics.f_curve(vote, gt)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "results" / "dec18_headroom" / "headroom.json"))
    args = ap.parse_args()
    out = Path(args.out)
    res = json.loads(out.read_text()) if out.exists() else {}
    with Pool(args.workers) as pool:
        for m in args.models:
            for ds in data.EVAL_DATASETS:
                if ds in res.get(m, {}):
                    continue
                if not data.run_dir(m, ds, "gc_zoom").exists():
                    print(f"{m} {ds}: no stored vote", flush=True)
                    continue
                per = list(pool.imap(partial(_image, sod_model=m, ds=ds), data.list_ids(ds), chunksize=16))
                f = {k: float(np.mean([r[k] for r in per], axis=0).max()) for k in ("sod", "vote", "oracle_all")}
                f["vote_share_of_oracle_gain"] = (f["vote"] - f["sod"]) / (f["oracle_all"] - f["sod"])
                f["vote_share_of_loss"] = (f["vote"] - f["sod"]) / (1 - f["sod"])
                f["oracle_share_of_loss"] = (f["oracle_all"] - f["sod"]) / (1 - f["sod"])
                f["n"] = len(per)
                res.setdefault(m, {})[ds] = f
                print(f"{m:12s} {ds:9s} SOD {f['sod']:.4f} vote {f['vote']:.4f} oracle {f['oracle_all']:.4f} "
                      f"vote/oracle gain {f['vote_share_of_oracle_gain']:.1%} vote/(1-F) {f['vote_share_of_loss']:.1%}"
                      f" oracle/(1-F) {f['oracle_share_of_loss']:.1%} (n={f['n']})", flush=True)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
