"""Jan 2 (review dec30b r01 M1, M5): read results/dec26_rungs/rungs<SUFFIX>.json with the residual groups vres, lres,
nres (scripts/dec26_rungs.py, each on its own generator).

Checks first that every value of rungs_dec27c.json is unchanged (as scripts/dec27c_report.py), then prints, for F^max,
validation thresholds (ftune) and cross-fitted thresholds (fsplit, held-out sets only), each residual group against the
Samba map, the vote and its plain counterpart, and lres against nres. + / - = 95% interval above / below zero.

  python -I scripts/jan02_resid_report.py results/dec26_rungs/rungs_jan02.json
"""
import json
import sys
from pathlib import Path



def same(a, b, path=""):                      # as scripts/dec27c_report.py
    if isinstance(a, dict):
        for k, v in a.items():
            if k in ("groups", "checks"):
                assert set(v) <= set(b[k]), path + "/" + k
                continue
            assert k in b, path + "/" + k
            same(v, b[k], path + "/" + k)
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]")
    elif isinstance(a, float):
        assert a == b or (a != a and b != b) or abs(a - b) < 1e-12, (path, a, b)
    else:
        assert a == b, (path, a, b)


R = Path(__file__).resolve().parents[1] / "results" / "dec26_rungs"
old = json.loads((R / "rungs_dec27c.json").read_text())
new = json.loads(Path(sys.argv[1]).read_text())
same(old, new)
print("every rungs_dec27c.json value unchanged")
D = new["datasets"]
PAIRS = ["vres-sod", "vres-vote", "vres-head", "vote-sod", "head-vote",
         "lres-sod", "lres-vote", "lres-lora", "lora-sod", "nres-sod", "nres-nonsam", "nonsam-sod", "lres-nres"]


def cell(ds, meas, k):
    r = D.get(ds, {}).get(meas, {}).get(k)
    if not r:
        return f"{'--':>24s}"
    lo, hi = r["ci"]
    s = "+" if lo > 0 else ("-" if hi < 0 else " ")
    return f"{r['mean']:+.4f} [{lo:+.4f},{hi:+.4f}]{s}"


for meas in ("fmax", "ftune", "fsplit"):
    sets = [ds for ds in D if meas in D[ds]]
    print(f"\n{meas}")
    for k in PAIRS:
        if not any(D[ds][meas].get(k) for ds in sets):
            continue
        print(f"  {k:12s}", " | ".join(f"{ds[:6]} {cell(ds, meas, k)}" for ds in sets))
