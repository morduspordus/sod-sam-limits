"""Dec 23 (draft7 review e, major 3c): Holm correction over the 35 control comparisons behind "the heads need SAM's
inputs of the right image" (supplementary Sect. headnull): the head with SAM's own inputs minus the same head retrained
with another image's SAM inputs, for the out-of-fold head (3 runs), the out-of-fold head with SAM's embedding
(3 runs), and the cross-fitted head (1 run), on the five benchmarks.

Inputs: results/bootstrap_cluster/samba_hz_{oof,oof_emb}_perm_s{0,1,2}.json (key o-x) and samba_hz_perm_cv.json
(key c-x), copied from the cluster (scripts/bootstrap_ci.py, 2000 paired resamples). Those files keep the 95% interval
and the share of resamples above zero, whose resolution (1/2000) is too coarse for 35 tests, so the two-sided p-value
is taken from a normal approximation to the bootstrap distribution, z = diff / ((hi - lo) / 3.92). The script checks
that the approximation agrees with the stored share where that share is informative (between 0.01 and 0.99).

  python -I scripts/dec23_holm_headnull.py
"""
import json
from math import erf, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "bootstrap_cluster"
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]


def phi(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def main():
    rows = []
    for name, key, runs in (("oof", "o-x", [f"samba_hz_oof_perm_s{s}" for s in range(3)]),
                            ("oof_emb", "o-x", [f"samba_hz_oof_emb_perm_s{s}" for s in range(3)]),
                            ("cv", "c-x", ["samba_hz_perm_cv"])):
        for f in runs:
            d = json.loads((SRC / f"{f}.json").read_text())
            for ds in BENCH:
                r = d[f"{key}/{ds}"]
                lo, hi = r["F_ci"]
                se = (hi - lo) / 3.92
                z = r["F_diff"] / se
                p = 2 * (1 - phi(abs(z)))
                pb = r["F_p_better"]
                if 0.01 < pb < 0.99:                    # the stored share is informative: check the approximation
                    assert abs((1 - phi(-z)) - pb) < 0.03, (f, ds, 1 - phi(-z), pb)
                rows.append(dict(head=name, run=f, ds=ds, diff=r["F_diff"], ci=[lo, hi], z=z, p=p, p_better=pb))
    m = len(rows)
    assert m == 35, m
    order = sorted(range(m), key=lambda i: rows[i]["p"])
    running = 0.0
    for rank, i in enumerate(order):                   # Holm step-down adjusted p-values
        running = max(running, min(1.0, (m - rank) * rows[i]["p"]))
        rows[i]["p_holm"] = running
    for r in rows:
        r["sig_raw"] = r["ci"][0] > 0
        r["sig_holm"] = r["p_holm"] < 0.05 and r["diff"] > 0
    out = {"m": m, "n_sig_raw": sum(r["sig_raw"] for r in rows), "n_sig_holm": sum(r["sig_holm"] for r in rows),
           "per_head": {h: {"n": sum(r["head"] == h for r in rows),
                            "sig_holm": sum(r["sig_holm"] for r in rows if r["head"] == h),
                            "max_p_holm_sig": max([r["p_holm"] for r in rows if r["head"] == h and r["sig_holm"]],
                                                  default=None)}
                        for h in ("oof", "oof_emb", "cv")},
           "not_sig_holm": [{k: r[k] for k in ("head", "run", "ds", "diff", "ci", "p", "p_holm")}
                            for r in rows if not r["sig_holm"]],
           "rows": rows}
    od = ROOT / "results" / "dec23_holm"
    od.mkdir(parents=True, exist_ok=True)
    (od / "headnull_holm.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("m", "n_sig_raw", "n_sig_holm", "per_head", "not_sig_holm")}, indent=1))


if __name__ == "__main__":
    main()
