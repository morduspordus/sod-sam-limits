"""Dec 27 (reviews dec26c item 4): apply the decision rule fixed before the result (paper repo,
reviews/dec27_dinofull_decision_rule.md) to the full DINOv2 head, from results/dec26_rungs/rungs_dec27.json.

Checks first that every value of the Dec 26 rungs.json is unchanged in rungs_dec27.json (exact; the new group draws its
runs from a separate generator), then prints, at validation thresholds on the five benchmarks, P1 = dinofull - embnm and
P2 = dinofull - nosam with their intervals, the outcome A/B/C, and the secondary numbers (dinofull - dinonm, gain over
the Samba map, held-out sets under both scorings).

  python -I scripts/dec27_dinofull_rule.py
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results" / "dec26_rungs"
old = json.loads((R / "rungs.json").read_text())
new = json.loads((R / "rungs_dec27.json").read_text())
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
HELD = ["HRSOD-TE-1k", "UHRSD-TE-1k", "THUR15K"]


def same(a, b, path=""):
    """every value of a is in b and equal; b may have more keys"""
    if isinstance(a, dict):
        assert isinstance(b, dict), path
        for k, v in a.items():
            if k == "groups":
                assert set(v) <= set(b[k]), path
                continue
            if k == "checks":
                assert set(v) <= set(b[k]), path
                continue
            assert k in b, path + "/" + k
            same(v, b[k], path + "/" + k)
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]")
    else:
        # nan in both counts as unchanged; 12 of 4076 interval ends differ by <= 1.3e-15 (float rounding in the
        # percentile), every mean and p-value is bit-identical
        assert a == b or (a != a and b != b) or abs(a - b) < 1e-12, (path, a, b)


same(old, new)
print("every Dec 26 value unchanged")


def sig(r):
    lo, hi = r["ci"]
    return "+" if lo > 0 else ("-" if hi < 0 else "0")


def show(meas, k, sets):
    out = []
    for ds in sets:
        r = new["datasets"][ds][meas].get(k)
        out.append(f"{ds} {r['mean']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]{sig(r)}" if r else f"{ds} --")
    print(f"{meas:5s} {k:18s} " + " | ".join(out))
    return [sig(new["datasets"][ds][meas][k]) for ds in sets if k in new["datasets"][ds][meas]]


print("runs used:", {ds: "dinofull" in new["datasets"][ds]["groups"] for ds in BENCH + HELD})
p1 = show("ftune", "dinofull-embnm", BENCH)
p2 = show("ftune", "dinofull-nosam", BENCH)
assert len(p1) == 5 and len(p2) == 5
neg, pos = p1.count("-"), p1.count("+")
outcome = "A" if neg >= 3 else ("C" if pos >= 3 else "B")
print(f"P1 significant negative {neg}, positive {pos} -> outcome {outcome}; P2 significant positive {p2.count('+')}")
print("secondary:")
for meas in ("ftune", "fmax"):
    show(meas, "dinofull-dinonm", BENCH)
    show(meas, "dinofull-sod", BENCH)
    show(meas, "embnm-sod", BENCH)
    show(meas, "dinonm-sod", BENCH)
    show(meas, "dinofull-sod", HELD)
    show(meas, "dinofull-embnm", HELD)
    show(meas, "dinofull-vote", HELD)
