"""Dec 22 (draft7 review): how much of the vote's F^max gain over Samba comes from pixels it adds outside S*?
Same decomposition as scripts/dec22_samft_reach.py: F(vote) - F(vote & S*), vote binary (gc_zoom), F as F^max of the benchmark-mean curve, S* Samba's map at
its benchmark F^max threshold (asserted equal to results/dec22_reach/reach.json). Check: F(vote) = reach.json vote.

  python -I scripts/dec22_vote_added.py --workers 12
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


def _image(id_, m, ds, ts):
    gt = data.load_gt(ds, id_)
    s = data.read_png(data.run_dir(m, ds, "sod") / f"{id_}.png")
    v = data.read_png(data.run_dir(m, ds, "gc_zoom") / f"{id_}.png") > 0
    s_star = (metrics._minmax(s) * 255).astype(np.uint8) >= ts
    return (metrics.f_curve(v.astype(np.uint8) * 255, gt),
            metrics.f_curve((v & s_star).astype(np.uint8) * 255, gt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["samba", "selfreformer"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    reach = json.loads((ROOT / "results" / "dec22_reach" / "reach.json").read_text())
    res = {}
    with Pool(args.workers) as pool:
        for m in args.models:
            res[m] = {}
            for ds in data.EVAL_DATASETS:
                r = reach[m][ds]
                R = pool.map(partial(_image, m=m, ds=ds, ts=r["threshold"]), data.list_ids(ds), chunksize=16)
                fv, fin = (float(np.mean([x[j] for x in R], axis=0).max()) for j in (0, 1))
                assert abs(fv - r["vote"]) < 1e-9, (m, ds, fv, r["vote"])
                res[m][ds] = dict(F_vote=fv, F_inside_only=fin, gain=fv - r["sod"], gain_from_added=fv - fin)
                print(f"{m} {ds} gain {fv - r['sod']:+.4f} from added {fv - fin:+.4f}", flush=True)
    print("check ok: F(vote) = reach.json")
    (ROOT / "results" / "dec22_reach" / "vote_added.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
