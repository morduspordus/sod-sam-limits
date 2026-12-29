"""Dec 29: which comparisons change significance when each rung's interval is that of its run mean (rungs_runmean.json,
scripts/dec26_rungs.py --runmean) instead of a single drawn run (rungs_dec27c.json, the paper's numbers)?

For every dataset, measure and pair: significant = the 95% interval excludes zero. Prints the pairs whose status
changes (only pairs of groups with more than one run can change), and the Holm families' significant lists of both.
The point estimates must be identical in both files (asserted, 1e-12), since only the intervals differ.

  python -I scripts/dec29_runmean_diff.py [old.json] [new.json]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
old_p = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "dec26_rungs" / "rungs_dec27c.json"
new_p = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results" / "dec26_rungs" / "rungs_runmean.json"
old, new = json.loads(old_p.read_text()), json.loads(new_p.read_text())
sig = lambda v: v["ci"][0] > 0 or v["ci"][1] < 0
n_cmp, flips = 0, []
for ds, ro in old["datasets"].items():
    rn = new["datasets"][ds]
    for meas in ("fmax", "ftune", "fsplit"):
        if meas not in ro:
            continue
        for k, vo in ro[meas].items():
            if k == "means" or k not in rn[meas]:
                continue
            vn = rn[meas][k]
            assert abs(vo["mean"] - vn["mean"]) < 1e-12, (ds, meas, k, vo["mean"], vn["mean"])
            n_cmp += 1
            if sig(vo) != sig(vn):
                flips.append((ds, meas, k, vo, vn))
print(f"{n_cmp} comparisons, {len(flips)} change significance")
for ds, meas, k, vo, vn in sorted(flips, key=lambda t: (t[2], t[1], t[0])):
    print(f"  {k:22s} {meas:6s} {ds:12s} D {vo['mean']:+.4f}  single run [{vo['ci'][0]:+.4f}, {vo['ci'][1]:+.4f}]"
          f"  run mean [{vn['ci'][0]:+.4f}, {vn['ci'][1]:+.4f}]  -> {'sig' if sig(vn) else 'n.s.'}")
for key in sorted(k for k in old if k.startswith("family")):
    a, b = set(old[key]["sig"]), set(new.get(key, {}).get("sig", []))
    if a != b:
        print(f"{key}: now also {sorted(b - a)}; no longer {sorted(a - b)}")
print("DIFF_DONE")
