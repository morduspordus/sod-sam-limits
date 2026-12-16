"""Dec 17 (CVIU reviews, 8-bit saturation): does the saturation of the SOD map explain the vote's gain better than the
map's F^max? Combines results/dec17_float/sat_stats.json (scripts/dec17_sat_stats.py: per model and benchmark the mean
per-image share of pixels at the vote's clip levels, "sat", and the map's F^max) with the vote's gains:
  released models   the fuse_eval jsons of Table 1 and Table suppl_partc (as fig_gain_strength.py)
  Samba checkpoints results/dec16_epochs/summary.json (Table suppl_epochs; samba_halfA = fold A epoch 50)
Checks: the map F^max recomputed from the stored maps equals the gain source's map F^max (1e-9 for the released
models; for the regenerated checkpoint maps the difference is reported and must stay below 5e-4).

Groups: released (7 models), ckpt (6 fold-A checkpoints), ckpt+samba (with the released Samba), all (13).
Per group: Spearman of the gain with F^max and with sat per benchmark; pooled within benchmark (each variable minus its
benchmark mean): Spearman, and OLS of the gain on F^max and sat (z-scored), with t values (residual dof = n - 2 -
number of benchmarks) and R^2 of each predictor alone and of both.

  python -I scripts/dec17_sat_analysis.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "dec17_float"
DS = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
PARTC = ROOT / "archive" / "sod_sam_fusion_prompt" / "import" / "partc"
RELEASED = {"samba": ROOT / "results" / "eval_samba_zoom_5300.json",
            "selfreformer": ROOT / "results" / "eval_selfreformer_zoom_5300.json",
            "mdsam": PARTC / "eval_partc_mdsam.json", "vscode": PARTC / "eval_partc_vscode.json",
            "vstpp": PARTC / "eval_partc_vstpp.json",
            "u2net": ROOT / "results" / "eval_u2net_zoom.json", "u2netp": ROOT / "results" / "eval_u2netp_zoom.json"}
CKPT = ["samba_A_early_ep2", "samba_A_early_ep5", "samba_A_early_ep8", "samba_A_ep30", "samba_A_ep40", "samba_halfA"]
GROUPS = {"released": list(RELEASED), "ckpt": CKPT, "ckpt+samba": CKPT + ["samba"], "all": list(RELEASED) + CKPT}
EXTRA = ("sat_hi", "sat_lo", "sat_strict", "satwrong", "nll")


def gains():
    out = {}
    for m, p in RELEASED.items():
        d = json.loads(p.read_text())["datasets"]
        v = [[x["Fmax"] for k, x in d[b].items() if k.startswith("v2:")] for b in DS]
        assert all(len(x) == 1 for x in v), p
        out[m] = {"map": [d[b]["sod"]["Fmax"] for b in DS], "gain": [x[0] - d[b]["sod"]["Fmax"] for x, b in zip(v, DS)]}
    s = json.loads((ROOT / "results" / "dec16_epochs" / "summary.json").read_text())
    assert s["datasets"] == DS
    for m in CKPT:
        out[m] = {"map": s["rows"][m]["map"], "gain": s["rows"][m]["gain"]}
    return out


def zs(x):
    return (x - x.mean()) / x.std()


def pooled(y, X):
    """y: models x benchmarks; X: dict name -> models x benchmarks. Within-benchmark demeaning, then OLS."""
    yd = (y - y.mean(0)).ravel()
    Xd = {k: (v - v.mean(0)).ravel() for k, v in X.items()}
    n, nb = yd.size, y.shape[1]
    res = {"n": n, "spearman": {k: list(map(float, spearmanr(yd, v))) for k, v in Xd.items()}}
    for keys in (["fmax"], ["sat"], ["fmax", "sat"]):
        A = np.stack([zs(Xd[k]) for k in keys], 1)
        coef, *_ = np.linalg.lstsq(A, yd, rcond=None)
        r = yd - A @ coef
        dof = n - len(keys) - nb
        s2 = (r @ r) / dof
        se = np.sqrt(np.diag(s2 * np.linalg.inv(A.T @ A)))
        res["+".join(keys)] = {"coef_per_sd": dict(zip(keys, map(float, coef))), "t": dict(zip(keys, map(float, coef / se))),
                               "r2": float(1 - (r @ r) / (yd @ yd)), "dof": dof}
    return res


def main():
    st = json.loads((OUT / "sat_stats.json").read_text())["datasets"]
    G = gains()
    checks = []
    for m in G:
        diff = max(abs(st[b][m]["fmax_map"] - G[m]["map"][j]) for j, b in enumerate(DS))
        tol = 1e-9 if m in RELEASED or m == "samba_halfA" else 5e-4
        assert diff < tol, (m, "map F^max of the stored maps differs from the gain source", diff)
        checks.append(f"{m}: map F^max max |diff| {diff:.2e} (< {tol:g})")
    rows = {m: {"map": G[m]["map"], "gain": G[m]["gain"], **{k: [st[b][m][k] for b in DS] for k in ("sat",) + EXTRA}}
            for m in G}
    print(f"{'model':18s} " + " ".join(f"{b:>22s}" for b in DS))
    print(f"{'':18s} " + " ".join(f"{'map  gain   sat  satw':>22s}" for _ in DS))
    for m, r in rows.items():
        print(f"{m:18s} " + " ".join(f"{r['map'][j]:.3f} {r['gain'][j]:+.3f} {r['sat'][j]:.3f} {r['satwrong'][j]:.4f}"
                                     for j in range(len(DS))))
    out = {"rows": rows, "checks": checks, "groups": {}}
    for g, ms in GROUPS.items():
        y = np.array([rows[m]["gain"] for m in ms])
        X = {"fmax": np.array([rows[m]["map"] for m in ms]), "sat": np.array([rows[m]["sat"] for m in ms])}
        X.update({k: np.array([rows[m][k] for m in ms]) for k in EXTRA})
        per = {b: {k: list(map(float, spearmanr(y[:, j], X[k][:, j]))) for k in ("fmax", "sat", "satwrong")}
               for j, b in enumerate(DS)}
        per_fs = {b: float(spearmanr(X["fmax"][:, j], X["sat"][:, j])[0]) for j, b in enumerate(DS)}
        out["groups"][g] = {"models": ms, "per_benchmark": per, "spearman_fmax_sat": per_fs, "pooled": pooled(y, X)}
        p = out["groups"][g]["pooled"]
        print(f"\n== {g} ({len(ms)} models)")
        for b in DS:
            print(f"  {b:10s} rho(gain, F^max) {per[b]['fmax'][0]:+.2f}  rho(gain, sat) {per[b]['sat'][0]:+.2f}  "
                  f"rho(gain, satwrong) {per[b]['satwrong'][0]:+.2f}  rho(F^max, sat) {per_fs[b]:+.2f}")
        print("  pooled within benchmark (n=%d): " % p["n"] + ", ".join(
            f"rho(gain, {k}) {v[0]:+.2f} (p {v[1]:.3f})" for k, v in p["spearman"].items()))
        for k in ("fmax", "sat", "fmax+sat"):
            r = p[k]
            print(f"  OLS gain ~ {k:9s}: R2 {r['r2']:.2f}; per SD " + ", ".join(
                f"{a} {r['coef_per_sd'][a] * 1000:+.2f}e-3 (t {r['t'][a]:+.1f})" for a in r["coef_per_sd"]) + f" (dof {r['dof']})")
    print("\nchecks:\n  " + "\n  ".join(checks))
    (OUT / "sat_analysis.json").write_text(json.dumps(out, indent=1))
    print("wrote", OUT / "sat_analysis.json")


if __name__ == "__main__":
    main()
