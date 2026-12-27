"""Dec 27 (reviews dec27): apply the two decision rules fixed before the results (paper repo,
reviews/dec27b_decision_rules.md) to results/dec26_rungs/rungs_dec27b.json.

Checks first that every value of rungs_dec27.json (Dec 26 values and the full DINOv2 head) is unchanged in
rungs_dec27b.json (each new group draws its runs from its own generator; interval ends may differ by float rounding,
< 1e-12), then prints, at validation thresholds on the five benchmarks:
  control 1  Q1 = strunk - dlora   (A: significantly positive on >= 3; C: significantly negative on >= 3; else B)
  control 2  Q2 = vstt - oof       (A: significantly negative on >= 3; C: significantly positive on >= 3; else B)
and the secondary numbers of each rule under both scorings, on the benchmarks and the held-out sets.

  python -I scripts/dec27b_rules.py
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results" / "dec26_rungs"
old = json.loads((R / "rungs_dec27.json").read_text())
new = json.loads((R / "rungs_dec27b.json").read_text())
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
HELD = ["HRSOD-TE-1k", "UHRSD-TE-1k", "THUR15K"]


def same(a, b, path=""):
    if isinstance(a, dict):
        assert isinstance(b, dict), path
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


same(old, new)
print("every rungs_dec27.json value unchanged")


def sig(r):
    lo, hi = r["ci"]
    return "+" if lo > 0 else ("-" if hi < 0 else "0")


def show(meas, k, sets):
    out, sg = [], []
    for ds in sets:
        r = new["datasets"][ds][meas].get(k)
        if r:
            out.append(f"{ds} {r['mean']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]{sig(r)}")
            sg.append(sig(r))
        else:
            out.append(f"{ds} --")
    print(f"{meas:5s} {k:14s} " + " | ".join(out))
    return sg


for g in ("strunk", "vstt"):
    print(g, "used on", [ds for ds in BENCH + HELD if g in new["datasets"][ds]["groups"]])

print("\nControl 1 (SAM's trunk, everything else random, against the DINOv2 network)")
q1 = show("ftune", "strunk-dlora", BENCH)
assert len(q1) == 5
pos, neg = q1.count("+"), q1.count("-")
print(f"Q1 significant positive {pos}, negative {neg} -> outcome {'A' if pos >= 3 else ('C' if neg >= 3 else 'B')}")
for meas in ("ftune", "fmax"):
    for k in ("strunk-sod", "strunk-fresh", "strunk-lora", "strunk-dlora"):
        show(meas, k, BENCH if k != "strunk-dlora" or meas != "ftune" else [])
        show(meas, k, HELD)

print("\nControl 2 (VST++-T's out-of-fold map in place of SAM's masks, against the head with SAM's masks)")
q2 = show("ftune", "vstt-oof", BENCH)
assert len(q2) == 5
pos, neg = q2.count("+"), q2.count("-")
print(f"Q2 significant negative {neg}, positive {pos} -> outcome {'A' if neg >= 3 else ('C' if pos >= 3 else 'B')}")
for meas in ("ftune", "fmax"):
    for k in ("vstt-sod", "vstt-nosam", "vstt-colreg", "vstt-oof"):
        show(meas, k, BENCH if k != "vstt-oof" or meas != "ftune" else [])
        show(meas, k, HELD)
