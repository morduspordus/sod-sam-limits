"""Dec 23: the CascadePSP numbers for the paper from results/dec23_cpsp/<tag>.json (scripts/dec23_nested_runs.py output).
Per dataset: mean F^max over runs, the gain over the Samba map with its nested 95% interval, against the vote, and the
rung SD (the largest SD over runs across the five benchmarks, ddof=1, as for the ladder's other rungs).

  python -I scripts/dec23_cpsp_numbers.py cpsp_oof cpsp_ft_oof [cpsp_soft_oof]
"""
import json
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[1] / "results" / "dec23_cpsp"
FIVE = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
for tag in sys.argv[1:]:
    r = json.loads((D / f"{tag}.json").read_text())
    print(f"== {tag} runs {r['runs']}")
    sds = []
    for ds, v in r["datasets"].items():
        runs = np.array(v["Fmax"]["runs"])
        sd = float(runs.std(ddof=1)) if len(runs) > 1 else float("nan")
        if ds in FIVE:
            sds.append(sd)
        lo, hi = v["gain_nested95"]
        s = (f"{ds:12s} F {runs.mean():.4f} runs {' '.join(f'{x:.4f}' for x in runs)} sod {v['Fmax']['sod']:.4f} "
             f"gain {v['gain_mean']:+.4f} [{lo:+.4f}, {hi:+.4f}] sig {lo > 0 or hi < 0} per-run gains "
             f"{' '.join(f'{x - v['Fmax']['sod']:+.4f}' for x in runs)}")
        if v.get("has_vote"):
            a, b = v["vs_vote_nested95"]
            s += f" | vote {v['Fmax']['vote']:.4f} vs {v['vs_vote_mean']:+.4f} [{a:+.4f}, {b:+.4f}]"
        print(s)
    print(f"rung SD {max(sds) if sds else float('nan'):.4f}")
