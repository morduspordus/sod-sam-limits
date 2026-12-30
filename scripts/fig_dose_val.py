"""Dec 30 (CVIU review dec30a: Fig. 3 was under F^max while Sect. 3.1 makes validation thresholds the measure): the
dose-response figure at validation thresholds. Same layout as scripts/fig_dose.py; each point is the vote's gain over
the degraded Samba map against that map's F at its own validation threshold (the threshold that maximizes its mean F
over MSOD + MSRA-B1K pooled), from results/dec27_dose_val/samba_<src>[_fNNN].json (the data of Table S7). Reference
points: Samba's and SelfReformer's own maps and the paper's vote, from results/dec26_measures/measures.json (Table 1).

Checks (asserted): each json's gain equals its vote minus its sod_ftune (1e-9); Samba's reference point equals the
ftune means of rungs_dec27b.json (sod, vote; 1e-9); the dose-1 map's F^max is within 1e-3 of SelfReformer's F^max.

  python -I scripts/fig_dose_val.py --out <paper>/fig/dose_response.pdf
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
    p = R / "dec27_dose_val" / (f"samba_{src}.json" if f == 1.0 and src in ("obj", "col")
                                else f"samba_{src}_f{int(round(f * 100)):03d}.json")
    return json.loads(p.read_text()) if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meas = json.loads((R / "dec26_measures" / "measures.json").read_text())["models"]
    rungs = json.loads((R / "dec26_rungs" / "rungs_dec27b.json").read_text())["datasets"]
    fig, grid = plt.subplots(2, 3, figsize=(6.7, 4.6))
    table = {}
    for i, b in enumerate(BENCH):
        ax = grid.flat[i]
        ref = {}
        for m in ("samba", "selfreformer"):
            r = meas[m]["datasets"][b]["rows"]
            ref[m] = (r["sod"]["Ftune"], r["vote"]["Ftune"] - r["sod"]["Ftune"], r["sod"]["Fmax"])
        want = rungs[b]["ftune"]["means"]
        assert abs(ref["samba"][0] - want["sod"]) < 1e-9 and abs(ref["samba"][1] - (want["vote"] - want["sod"])) < 1e-9, b
        for src, name, c, mk in SRC:
            xs, ys = [], []
            for f in FRACS:
                d = load(src, f)
                if d is None:
                    continue
                r = d["datasets"][b]
                assert abs(r["gain"] - (r["vote"] - r["sod_ftune"])) < 1e-9, (src, f, b)
                if f == 1.0:
                    assert abs(r["sod_fmax"] - ref["selfreformer"][2]) < 1e-3, (src, b, r["sod_fmax"])
                xs.append(r["sod_ftune"]); ys.append(r["gain"])
                table.setdefault(b, {}).setdefault(src, {})[f] = (r["sod_ftune"], r["gain"])
            s0, g0 = ref["samba"][0], ref["samba"][1]
            ax.plot([s0] + xs, [g0 * 1000] + [y * 1000 for y in ys], color=c, lw=1.4, marker=mk, ms=5.5,
                    mfc=c, mec="white", mew=0.6, label=name if i == 0 else None, zorder=3)
        (s0, g0, _), (s1, g1, _) = ref["samba"], ref["selfreformer"]
        ax.scatter([s0], [g0 * 1000], marker="D", s=46, color="0.25", zorder=4, label="Samba" if i == 0 else None)
        ax.scatter([s1], [g1 * 1000], marker="*", s=110, facecolors="none", edgecolors="black", linewidths=1.1, zorder=5,
                   label="SelfReformer" if i == 0 else None)
        ax.set_title(b, fontsize=11.5)
        ax.tick_params(labelsize=9)
        ax.grid(True, color="0.9", lw=0.6, zorder=0)
        ax.set_ylim(bottom=0)
        if i >= 2:
            ax.set_xlabel("SOD map $F_\\beta$ (val.)", fontsize=10.5)
        if i in (0, 3):
            ax.set_ylabel("vote gain ($10^{-3}$)", fontsize=10.5)
        table[b]["samba"], table[b]["selfreformer"] = ref["samba"][:2], ref["selfreformer"][:2]
    leg = grid.flat[5]
    leg.axis("off")
    h, l = grid.flat[0].get_legend_handles_labels()
    leg.legend(h, l, loc="center", fontsize=9.5, frameon=False, title="Samba's maps degraded by", title_fontsize=9.5)
    fig.tight_layout()
    fig.savefig(a.out, bbox_inches="tight")
    out = R / "dec27_dose_val" / "dose_table_val.json"
    out.write_text(json.dumps(table, indent=1))
    for b in BENCH:
        print(b, "samba %+.4f selfreformer %+.4f |" % (table[b]["samba"][1], table[b]["selfreformer"][1]),
              " | ".join(f"{s}: " + " ".join(f"{f}:{v[1]:+.4f}" for f, v in sorted(table[b][s].items()))
                         for s in ("obj", "col", "mor") if s in table[b]))
    print("wrote", a.out, out)


if __name__ == "__main__":
    main()
