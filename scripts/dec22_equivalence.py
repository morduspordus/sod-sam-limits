"""Dec 22 (draft7 review, major 1): equivalence checks for the paper's "no more / level / close" claims.

Paired bootstrap over images exactly as scripts/bootstrap_ci.py (per-image F curves, F^max of the resampled mean
curve, same resample for all methods, rng 0, 2000 resamples), but reporting the 90% percentile interval of each
difference: the two one-sided tests (TOST) at level .05 declare equivalence within +-delta when this interval lies
inside (-delta, +delta). delta = .005, the spread between evaluation toolboxes (Sect. 4.1).
Also prints each method's F^max, to check the runs against Table 5 (--expect name=v1,v2,... asserted within .0005).

  python -I scripts/dec22_equivalence.py --workers 14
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
MAPS = {"sod": ("samba", "sod"), "vote": ("samba", "gc_zoom"), "head_s0": ("samba_hz", "sod"),
        "head_s1": ("samba_hz_s1", "sod"), "head_s2": ("samba_hz_s2", "sod"), "head_cv": ("samba_hz_cv", "sod")}
PAIRS = [("head_s0", "vote"), ("head_s1", "vote"), ("head_s2", "vote"), ("head_cv", "vote")]
# Table 5 (rounded): head on MSRA-B4K, head on DUTS-TR out-of-fold, cross-fitted head
EXPECT = {"sod": [.931, .965, .862, .894, .952], "vote": [.939, .967, .866, .896, .954],
          "head_cv": [.940, .970, .868, .900, .957]}


def _image(id_, ds):
    g = data.load_gt(ds, id_)
    out = []
    for run, sub in MAPS.values():
        p = data.read_png(data.run_dir(run, ds, sub) / f"{id_}.png")
        assert p.shape == g.shape, (run, ds, id_, p.shape, g.shape)
        out.append(metrics.f_curve(p, g))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--delta", type=float, default=0.005)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    names = list(MAPS)
    rng = np.random.default_rng(0)
    res = {}
    with Pool(args.workers) as pool:
        for k, ds in enumerate(data.EVAL_DATASETS):
            recs = pool.map(partial(_image, ds=ds), data.list_ids(ds), chunksize=32)
            F = np.stack([[r[j] for r in recs] for j in range(len(names))])      # methods x images x 256
            full = F.mean(1).max(-1)
            for nm, v in EXPECT.items():
                assert abs(full[names.index(nm)] - v[k]) <= 0.0005 + 1e-9, (ds, nm, full[names.index(nm)], v[k])
            n = F.shape[1]
            idx = rng.integers(0, n, size=(args.b, n))
            fmax = np.stack([F[:, ix].mean(1).max(-1) for ix in idx])
            res[ds] = {"fmax": dict(zip(names, map(float, full)))}
            for a, b in PAIRS:
                d = fmax[:, names.index(a)] - fmax[:, names.index(b)]
                lo, hi = np.percentile(d, [5, 95])
                lo95, hi95 = np.percentile(d, [2.5, 97.5])
                diff = float(full[names.index(a)] - full[names.index(b)])
                eq = bool(-args.delta < lo and hi < args.delta)
                res[ds][f"{a}-{b}"] = dict(diff=diff, ci90=[float(lo), float(hi)], ci95=[float(lo95), float(hi95)],
                                           equivalent=eq)
                print(f"{ds} {a}-{b} {diff:+.4f} 90% [{lo:+.4f}, {hi:+.4f}] equivalent(+-{args.delta}) {eq}",
                      flush=True)
    print("check ok: F^max = Table 5 within rounding")
    od = ROOT / "results" / "dec22_equivalence"
    od.mkdir(parents=True, exist_ok=True)
    (od / "local_pairs.json").write_text(json.dumps(dict(delta=args.delta, b=args.b, res=res), indent=1))


if __name__ == "__main__":
    main()
