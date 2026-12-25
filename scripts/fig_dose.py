"""Dec 25 (review dec24e M5): the dose-response figure. The vote's gain over the degraded Samba map against that
map's F^max, for three sources of error (SAM's automatic masks, colour regions, blur/dilate/erode) at 0.5, 1, 1.5,
2, 2.5 times the F^max drop from Samba to SelfReformer (target F = F_samba - frac (F_samba - F_SR); morph to 2.0),
with Samba's own maps (frac 0) and SelfReformer as reference points. Data: results/dec24_dose/eval_*.json and
results/dec23_degrade_samba/eval_samba_{obj,col}.json (frac 1). Every value is checked against its json's own
F^max entries; the frac-1 SOD F^max must equal SelfReformer's to 1e-3.

  python -I scripts/fig_dose.py --out <paper>/fig/dose_response.pdf
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt  # noqa: E402

R = Path(__file__).resolve().parents[1] / "results"
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
SRC = [("obj", "SAM's automatic masks", "#0072B2", "o"), ("col", "color regions", "#E69F00", "s"),
       ("mor", "blur, dilate, erode", "#CC79A7", "^")]
FRACS = [0.5, 1.0, 1.5, 2.0, 2.5]


def load(src, f):
    if f == 1.0 and src in ("obj", "col"):
        p = R / "dec23_degrade_samba" / f"eval_samba_{src}.json"
    else:
        p = R / "dec24_dose" / f"eval_samba_{src}_f{int(round(f * 100)):03d}.json"
    return json.loads(p.read_text()) if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fig, grid = plt.subplots(2, 3, figsize=(6.7, 4.6))
    ref = None
    table = {}
    for i, b in enumerate(BENCH):
        ax = grid.flat[i]
        for src, name, c, m in SRC:
            xs, ys = [], []
            for f in FRACS:
                d = load(src, f)
                if d is None:
                    continue
                r = d["datasets"][b]
                assert abs(r["gain"] - (r["Fmax"]["vote"] - r["Fmax"]["sod"])) < 1e-9, (src, f, b)
                if f == 1.0:
                    assert abs(r["Fmax"]["sod"] - r["selfreformer"]["sod"]) < 1e-3, (src, b, r["Fmax"]["sod"])
                if ref is None or b not in ref:
                    ref = ref or {}
                    ref[b] = (r["samba"]["sod"], r["samba"]["gain"], r["selfreformer"]["sod"], r["selfreformer"]["gain"])
                xs.append(r["Fmax"]["sod"]); ys.append(r["gain"])
                table.setdefault(b, {}).setdefault(src, {})[f] = (r["Fmax"]["sod"], r["gain"], r["share"])
            s0, g0 = ref[b][0], ref[b][1]
            ax.plot([s0] + xs, [g0 * 1000] + [y * 1000 for y in ys], color=c, lw=1.4, marker=m, ms=5.5,
                    mfc=c, mec="white", mew=0.6, label=name if i == 0 else None, zorder=3)
        s0, g0, s1, g1 = ref[b]
        ax.scatter([s0], [g0 * 1000], marker="D", s=46, color="0.25", zorder=4, label="Samba" if i == 0 else None)
        ax.scatter([s1], [g1 * 1000], marker="*", s=110, facecolors="none", edgecolors="black", linewidths=1.1, zorder=5,
                   label="SelfReformer" if i == 0 else None)
        ax.set_title(b, fontsize=11.5)
        ax.tick_params(labelsize=9)
        ax.grid(True, color="0.9", lw=0.6, zorder=0)
        ax.set_ylim(bottom=0)
        if i >= 2:
            ax.set_xlabel("SOD map $F^{\\max}_\\beta$", fontsize=10.5)
        if i in (0, 3):
            ax.set_ylabel("vote gain ($10^{-3}$)", fontsize=10.5)
    leg = grid.flat[5]
    leg.axis("off")
    h, l = grid.flat[0].get_legend_handles_labels()
    leg.legend(h, l, loc="center", fontsize=9.5, frameon=False, title="Samba's maps degraded by", title_fontsize=9.5)
    fig.tight_layout()
    fig.savefig(a.out, bbox_inches="tight")
    out = R / "dec24_dose" / "dose_table.json"
    out.write_text(json.dumps(table, indent=1))
    for b in BENCH:
        print(b, " | ".join(f"{s}: " + " ".join(f"{f}:{v[1]:+.4f}/{v[2]:.0%}" for f, v in sorted(table[b][s].items())) for s in table[b]))
    print("wrote", a.out, out)


if __name__ == "__main__":
    main()
