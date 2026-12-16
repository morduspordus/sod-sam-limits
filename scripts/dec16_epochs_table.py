"""Dec 16 (reviewer M6): the vote's gain against the map's F^max within one Samba architecture (fold-A checkpoints),
next to the released Samba and SelfReformer.

Inputs: the dec16_half_eval.py results of each checkpoint (results/dec16_epochs/<model>.json, run name "ep") and of
samba_halfA = fold A epoch 50 (results/dec16_half/half_vs_released.json, run name "half"), and their tune2 jsons
(a, b, d). Output: results/dec16_epochs/summary.json and a printed table; Pearson and Spearman correlations of the
gain with the map's F^max over the Samba checkpoints (released Samba included), per benchmark and pooled over the
benchmarks after removing each benchmark's mean (within-benchmark).

  python -I scripts/dec16_epochs_table.py samba_A_ep30 samba_A_ep40 ...
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "dec16_epochs"
DS = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
TUNE = "_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json"


def tune_json(model):
    """The tune2 result, in results/tune2 or copied next to the evaluations (dec16_epochs, dec16_half)."""
    for d in ("tune2", "dec16_epochs", "dec16_half"):
        p = ROOT / "results" / d / f"{model}{TUNE}"
        if p.exists():
            return p
    raise FileNotFoundError(f"{model}{TUNE}")


def load(model):
    if model == "samba_halfA":
        ev, run = json.loads((ROOT / "results" / "dec16_half" / "half_vs_released.json").read_text()), "half"
    else:
        ev, run = json.loads((OUT / f"{model}.json").read_text()), "ep"
    assert ev["runs"][run]["sod_model"] == model, (model, ev["runs"][run]["sod_model"])
    th = json.loads(tune_json(model).read_text())["params"]
    assert th == ev["runs"][run]["params"], model
    return ev, run, th


def main():
    models = sys.argv[1:] + ["samba_halfA"]
    rows, ref = {}, None
    for m in models:
        ev, run, th = load(m)
        rows[m] = {"map": [ev["datasets"][d][run]["fmax_map"] for d in DS],
                   "gain": [ev["datasets"][d][run]["gain"] for d in DS],
                   "ci": [ev["datasets"][d][run]["gain_ci"] for d in DS],
                   "vs_samba": [ev["datasets"][d][f"{run}-samba"] for d in DS],
                   "a": th["a"], "b": th["b"], "d": th["d"]}
        rel = {k: {"map": [ev["datasets"][d][k]["fmax_map"] for d in DS], "gain": [ev["datasets"][d][k]["gain"] for d in DS],
                   "ci": [ev["datasets"][d][k]["gain_ci"] for d in DS]} for k in ("samba", "sr")}
        if ref is None:
            ref = rel
        assert np.allclose([ref[k]["gain"] for k in ref], [rel[k]["gain"] for k in rel], atol=1e-12, rtol=0), m
    for k, f in (("samba", "samba"), ("sr", "selfreformer")):
        th = json.loads(tune_json(f).read_text())["params"]
        rows["released_" + f] = {**ref[k], "a": th["a"], "b": th["b"], "d": th["d"]}
    order = sorted([m for m in rows if m != "released_selfreformer"], key=lambda m: rows[m]["map"][0])
    order.append("released_selfreformer")
    print(f"{'checkpoint':22s} " + " ".join(f"{d[:6]:>6s}" for d in DS) + " | "
          + " ".join(f"{'gain ' + d[:6]:>24s}" for d in DS) + " |      a      b      d")
    for m in order:
        r = rows[m]
        print(f"{m:22s} " + " ".join(f"{x:.4f}" for x in r["map"]) + " | "
              + " ".join(f"{g:+.4f} [{c[0]:+.4f},{c[1]:+.4f}]" for g, c in zip(r["gain"], r["ci"]))
              + f" | {r['a']:6.2f} {r['b']:6.2f} {r['d']:6.2f}")
    samba = [m for m in order if m != "released_selfreformer"]
    M = np.array([rows[m]["map"] for m in samba])       # models x benchmarks
    G = np.array([rows[m]["gain"] for m in samba])
    corr = {}
    for j, d in enumerate(DS):
        corr[d] = {"pearson": float(pearsonr(M[:, j], G[:, j])[0]), "spearman": float(spearmanr(M[:, j], G[:, j])[0]),
                   "slope": float(np.polyfit(M[:, j], G[:, j], 1)[0])}
    Mc, Gc = (M - M.mean(0)).ravel(), (G - G.mean(0)).ravel()
    corr["pooled_within_benchmark"] = {"pearson": float(pearsonr(Mc, Gc)[0]), "spearman": float(spearmanr(Mc, Gc)[0]),
                                       "slope": float(np.polyfit(Mc, Gc, 1)[0])}
    print(f"\ngain vs map F^max over the {len(samba)} Samba models:")
    for k, v in corr.items():
        print(f"  {k:24s} Pearson {v['pearson']:+.2f}  Spearman {v['spearman']:+.2f}  slope {v['slope']:+.3f}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({"datasets": DS, "rows": rows, "order": order,
                                                   "samba_models": samba, "corr": corr}, indent=1))
    print("wrote", OUT / "summary.json")


if __name__ == "__main__":
    main()
