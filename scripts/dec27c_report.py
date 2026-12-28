"""Dec 27 evening (reviews dec27c): read results/dec26_rungs/rungs_dec27c.json.

Checks first that every value of rungs_dec27b.json is unchanged (new groups draw from their own generators; interval ends
may differ by float rounding < 1e-12), then prints
  1. the confirmatory held-out family (seven rungs x three sets, Holm over 21) against the vote and, post hoc, against
     the Samba map, under F^max, at validation thresholds and at cross-fitted thresholds (fsplit), with the vote's own
     change from the Samba map;
  2. the training-data contrast off the benchmarks: the decoder adapted on DUTS-TR minus the decoder adapted on
     MSRA-B4K (both prompts), the DUTS-TR head minus our first-protocol head, and each against the Samba map;
  3. equivalence at +-.005 and +-.002 (90% interval inside the margin) for SAM's trunk vs the DINOv2 network and the
     related encoder contrasts, on the benchmarks and the held-out sets.

  python -I scripts/dec27c_report.py
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results" / "dec26_rungs"
old = json.loads((R / "rungs_dec27b.json").read_text())
new = json.loads((R / "rungs_dec27c.json").read_text())
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
HELD = ["HRSOD-TE-1k", "UHRSD-TE-1k", "THUR15K"]
FAMILY1 = ["head", "conf_p2", "oof", "oofemb", "colreg", "dec", "lora"]


def same(a, b, path=""):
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


same(old, new)
print("every rungs_dec27b.json value unchanged")
D = new["datasets"]


def cell(ds, meas, k, holm=None):
    r = D[ds].get(meas, {}).get(k)
    if not r:
        return f"{'--':>26s}"
    lo, hi = r["ci"]
    s = "+" if lo > 0 else ("-" if hi < 0 else " ")
    h = ""
    if holm:
        p = r.get(holm)
        h = "H" if p is not None and p < .05 else " "
    return f"{r['mean']:+.4f} [{lo:+.4f},{hi:+.4f}]{s}{h}"


print("\n1. Held-out family (H = significant after Holm over 21; +/- = 95% interval excludes zero)")
for meas in ("fmax", "ftune", "fsplit"):
    print(f"\n  {meas}  vote - Samba map:", " | ".join(f"{ds[:5]} {cell(ds, meas, 'vote-sod')}" for ds in HELD))
    for ref in ("vote", "sod"):
        fam = new.get(f"family1_{ref}_{meas}", {})
        print(f"  {meas} rungs - {ref} ({fam.get('n_tests')} tests, {len(fam.get('sig', []))} significant)")
        for u in FAMILY1:
            print(f"    {u:8s}", " | ".join(cell(ds, meas, f"{u}-{ref}", f"p_holm1_{ref}") for ds in HELD))

print("\n2. Training data off the benchmarks (DUTS-TR minus MSRA-B4K, same network)")
for meas in ("fmax", "ftune", "fsplit"):
    for k in ("dec-dec4kh", "dec_p2-dec4kh_p2", "oof-head", "oof_p2-head_p2", "dec4kh-sod", "dec4kh_p2-sod", "dec-sod",
              "head-sod"):
        print(f"  {meas:6s} {k:17s}", " | ".join(cell(ds, meas, k) for ds in HELD))

print("\n3. Equivalence (90% interval inside the margin)")
for meas in ("ftune", "fmax"):
    for k in ("strunk-dlora", "strunk-fresh", "strunk-lora", "dlora-fresh", "dlora-lora"):
        out = []
        for ds in BENCH + HELD:
            r = D[ds][meas].get(k)
            if not r:
                out.append(f"{ds[:5]} --")
                continue
            lo, hi = r["ci90"]
            e5 = "E5" if -.005 < lo and hi < .005 else "  "
            e2 = "E2" if -.002 < lo and hi < .002 else "  "
            out.append(f"{ds[:5]} {r['mean']:+.4f} [{lo:+.4f},{hi:+.4f}]{e5}{e2}")
        print(f"  {meas:5s} {k:13s}", " | ".join(out))
