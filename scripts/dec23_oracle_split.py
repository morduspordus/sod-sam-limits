"""Dec 23 (review f, Other 1 and Major 2): split the per-image oracle's gain into what SAM's masks change inside and
outside the SOD mask, with the paper's prompt (mask_zoom) and with the box prompt (mask_zoom_logit_box).

Per SOD model and benchmark, S* = the SOD map at its benchmark F^max threshold (as scripts/dec22_reach.py). For each of
SAM's three masks M, two edited candidates:
  inside   M & S*        (SAM's labels inside S*, S*'s labels outside it: only removals from S*)
  outside  S* | M        (S*'s labels inside S*, SAM's labels outside it: only additions to S*)
Oracles, per image the best of the SOD map's curve and the candidates' curves (ties to the SOD map):
  full     the SOD map and the three masks M (reproduces results/dec22_reach/reach.json for mask_zoom, asserted)
  inside   the SOD map and the three M & S*
  outside  the SOD map and the three S* | M
Reported: the gain of each over the SOD map's F^max and the inside and outside gains as shares of the full gain.

  python -I scripts/dec23_oracle_split.py --workers 12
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
PROMPTS = {"paper": "sam_mask_zoom", "box": "sam_mask_zoom_logit_box"}


def _best(cs):
    return cs[int(np.argmax([c.max() for c in cs]))]


def _sod_curve(id_, m, ds):
    gt = data.load_gt(ds, id_)
    return metrics.f_curve(data.read_png(data.run_dir(m, ds, "sod") / f"{id_}.png"), gt)


def _image(id_, m, ds, thr, sub):
    gt = data.load_gt(ds, id_)
    sod = data.read_png(data.run_dir(m, ds, "sod") / f"{id_}.png")
    s_star = (metrics._minmax(sod) * 255).astype(np.uint8) >= thr
    c_sod = metrics.f_curve(sod, gt)
    d = data.run_dir(m, ds, sub)
    sams = [data.read_png(d / f"{id_}_{k}.png") > 0 for k in (1, 2, 3)]
    f = lambda x: metrics.f_curve(x.astype(np.uint8) * 255, gt)   # noqa: E731
    return np.stack([c_sod, _best([c_sod] + [f(k) for k in sams]), _best([c_sod] + [f(k & s_star) for k in sams]),
                     _best([c_sod] + [f(k | s_star) for k in sams])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["samba", "selfreformer"])
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    ref = json.loads((ROOT / "results" / "dec22_reach" / "reach.json").read_text())
    res = {}
    with Pool(args.workers) as pool:
        for m in args.models:
            res[m] = {}
            for ds in data.EVAL_DATASETS:
                ids = data.list_ids(ds)
                thr = 255 - int(np.argmax(np.mean(pool.map(partial(_sod_curve, m=m, ds=ds), ids, chunksize=16), axis=0)))
                assert thr == ref[m][ds]["threshold"], (m, ds, thr)
                res[m][ds] = {}
                for p, sub in PROMPTS.items():
                    C = np.stack(pool.map(partial(_image, m=m, ds=ds, thr=thr, sub=sub), ids, chunksize=16))
                    sod, full, ins, out = C.mean(0).max(-1)
                    if p == "paper":
                        assert abs(sod - ref[m][ds]["sod"]) < 1e-9 and abs(full - ref[m][ds]["oracle_all"]) < 1e-9, (m, ds)
                    g = full - sod
                    rec = dict(sod=float(sod), full=float(full), inside=float(ins), outside=float(out),
                               gain_full=float(g), gain_inside=float(ins - sod), gain_outside=float(out - sod),
                               share_inside=float((ins - sod) / g), share_outside=float((out - sod) / g))
                    res[m][ds][p] = rec
                    print(f"{m} {ds} {p:5s} gain full {g:+.4f} inside {rec['gain_inside']:+.4f} "
                          f"({rec['share_inside']:.0%}) outside {rec['gain_outside']:+.4f} ({rec['share_outside']:.0%})",
                          flush=True)
    od = ROOT / "results" / "dec23_oracle_split"
    od.mkdir(parents=True, exist_ok=True)
    (od / "oracle_split.json").write_text(json.dumps(res, indent=1))
    print("check ok: paper prompt reproduces dec22_reach (sod, oracle_all); wrote", od / "oracle_split.json")


if __name__ == "__main__":
    main()
