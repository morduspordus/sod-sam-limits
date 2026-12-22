"""Dec 22 (CVIU review concern 5): the earlier-vs-recent comparison as a test over SOD MODELS, not over images.

Exact permutation test over the C(7,3) = 35 ways to label three of the seven SOD models "earlier": statistic
D = mean(earlier) - mean(recent) of a per-model quantity; one-sided p = share of the 35 labelings with D >= the observed
D (the observed one included, so p >= 1/35 = .029). Per benchmark, and for the mean over the five benchmarks (the
same labeling on every benchmark). Quantities:
  gain_03, share_03   the vote's F^max gain and its share of the oracle's gain (results/dec18_headroom/headroom.json)
  gain_p2, share_p2   the same with the box prompt (results/dec21_p2/models_<m>.json, p2)
  gain_b1             the vote retuned for beta^2 = 1, F_1 gain (results/dec22_beta1/<m>.json), if all seven exist
Writes results/dec22_model_perm.json.

  python -I scripts/dec22_model_perm.py
"""
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EARLIER = ("selfreformer", "u2net", "u2netp")
MODELS = EARLIER + ("samba", "mdsam", "vscode", "vstpp")
DS = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]


def values():
    H = json.loads((ROOT / "results" / "dec18_headroom" / "headroom.json").read_text())
    v = {"gain_03": {m: [H[m][d]["vote"] - H[m][d]["sod"] for d in DS] for m in MODELS},
         "share_03": {m: [H[m][d]["vote_share_of_oracle_gain"] for d in DS] for m in MODELS}}
    P = {m: json.loads((ROOT / "results" / "dec21_p2" / f"models_{m}.json").read_text())["datasets"] for m in MODELS}
    v["gain_p2"] = {m: [P[m][d]["p2"]["gain"] for d in DS] for m in MODELS}
    v["share_p2"] = {m: [P[m][d]["p2"]["share"] for d in DS] for m in MODELS}
    b1 = [ROOT / "results" / "dec22_beta1" / f"{m}.json" for m in MODELS]
    if all(p.exists() for p in b1):
        B = {m: json.loads(p.read_text())["datasets"] for m, p in zip(MODELS, b1)}
        v["gain_b1"] = {m: [B[m][d]["gain"] for d in DS] for m in MODELS}
    return v


def perm_test(x):
    """x: model -> array over benchmarks (or scalar). Returns observed D and p over the 35 labelings."""
    def stat(e):
        r = [m for m in MODELS if m not in e]
        return np.mean([x[m] for m in e], axis=0) - np.mean([x[m] for m in r], axis=0)
    obs = stat(EARLIER)
    perms = [stat(e) for e in itertools.combinations(MODELS, 3)]
    assert len(perms) == 35
    p = np.mean([d >= obs - 1e-12 for d in perms], axis=0)
    return obs, p


def main():
    out = {}
    for q, x in values().items():
        xs = {m: np.asarray(v) for m, v in x.items()}
        obs, p = perm_test(xs)
        mobs, mp = perm_test({m: float(np.mean(v)) for m, v in xs.items()})
        separated = [bool(min(xs[m][j] for m in EARLIER) > max(xs[m][j] for m in MODELS if m not in EARLIER))
                     for j in range(len(DS))]
        out[q] = {"per_benchmark": {d: {"D": float(obs[j]), "p": float(p[j]), "all_earlier_above": separated[j]}
                                    for j, d in enumerate(DS)},
                  "mean_over_benchmarks": {"D": float(mobs), "p": float(mp)}}
        print(f"{q:9s} " + "  ".join(f"{d} D={obs[j]:+.4f} p={p[j]:.3f}{'*' if separated[j] else ''}"
                                     for j, d in enumerate(DS)) + f" | mean D={mobs:+.4f} p={mp:.3f}")
    (ROOT / "results" / "dec22_model_perm.json").write_text(json.dumps(out, indent=1))
    print("wrote results/dec22_model_perm.json  (* = every earlier model above every recent one)")


if __name__ == "__main__":
    main()
