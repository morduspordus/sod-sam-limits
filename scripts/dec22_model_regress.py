"""Dec 22 (draft7 review, major 3): does the earlier/recent split explain the vote's gain beyond the map's strength?

Per benchmark, over the seven SOD models (results/dec18_headroom/headroom.json: sod = F^max of the SOD map, vote):
  gain = vote - sod;  OLS  gain ~ 1 + F^max(sod) + earlier
The group coefficient c is tested by the exact permutation test over the 35 ways to call three models earlier,
with F^max held fixed (one-sided, c > 0), and the same for the mean over benchmarks. Also reported: the slope of
gain on F^max within each group, and whether earlier = the three weakest maps on that benchmark.

  python -I scripts/dec22_model_regress.py
"""
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
H = json.loads((ROOT / "results" / "dec18_headroom" / "headroom.json").read_text())
MODELS = ["selfreformer", "u2net", "u2netp", "samba", "mdsam", "vscode", "vstpp"]
EARLIER = {"selfreformer", "u2net", "u2netp"}
DS = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]


def coef(gain, f, grp):
    X = np.column_stack([np.ones_like(f), f, grp])
    beta, *_ = np.linalg.lstsq(X, gain, rcond=None)
    return beta


def test(gain, f):
    obs_grp = np.array([m in EARLIER for m in MODELS], float)
    obs = coef(gain, f, obs_grp)
    cs = []
    for comb in itertools.combinations(range(7), 3):
        g = np.zeros(7)
        g[list(comb)] = 1
        cs.append(coef(gain, f, g)[2])
    cs = np.array(cs)
    return obs, float(np.mean(cs >= obs[2] - 1e-12))


def main():
    res = {}
    G, Fm = [], []
    for ds in DS:
        f = np.array([H[m][ds]["sod"] for m in MODELS])
        gain = np.array([H[m][ds]["vote"] - H[m][ds]["sod"] for m in MODELS])
        G.append(gain); Fm.append(f)
        (a, b, c), p = test(gain, f)
        weakest = set(np.array(MODELS)[np.argsort(f)[:3]])
        res[ds] = dict(slope_fmax=float(b), group_coef=float(c), p_group=p, earlier_are_weakest=weakest == EARLIER)
        print(f"{ds}: gain = {a:+.3f} {b:+.3f}*Fmax {c:+.4f}*earlier, p(group | Fmax) = {p:.3f}, "
              f"earlier = three weakest: {weakest == EARLIER}")
    (a, b, c), p = test(np.mean(G, 0), np.mean(Fm, 0))
    res["mean"] = dict(slope_fmax=float(b), group_coef=float(c), p_group=p)
    print(f"mean over benchmarks: {b:+.3f}*Fmax {c:+.4f}*earlier, p = {p:.3f}")
    (ROOT / "results" / "dec22_model_regress.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
