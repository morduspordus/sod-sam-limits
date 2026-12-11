"""Supplementary table: the vote's gain per SOD model, raw and at equal per-image SOD quality
(results/dec10/gain_vs_quality.json from gain_vs_quality.py, jobs/dec10/gain_quality_all.sbatch).

  python scripts/gain_quality_table.py --paper ../../Papers/VisualComputer2026
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DS = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
NAME = {"u2netp": "U$^2$-Netp", "u2net": "U$^2$-Net", "selfreformer": "SelfReformer", "mdsam": "MDSAM",
        "vscode": "VSCode-S", "vstpp": "VST++-B", "samba": "Samba"}
WEAK = ("u2netp", "u2net", "selfreformer")


def g(v):
    return f"{1000 * v:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True)
    args = ap.parse_args()
    d = json.loads((ROOT / "results" / "dec10" / "gain_vs_quality.json").read_text())
    M = d["models"]
    rows = []
    for k, m in enumerate(M):
        if k == len(WEAK):
            rows.append(r"\midrule")
        cells = []
        for ds in DS:
            r = d[ds]
            lo, hi = r["gain_adj_ci"][k]
            cells.append(f"{g(r['gain_raw'][k])} & {g(r['gain_adj'][k])} {{\\scriptsize [{g(lo)}, {g(hi)}]}}")
        rows.append(f"{NAME[m]} & " + " & ".join(cells) + r" \\")
    hdr = " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{ds}}}" for ds in DS) + r" \\"
    cm = "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(DS)))
    sub = "SOD model & " + " & ".join(["raw & equal quality"] * len(DS)) + r" \\"
    cap = (r"The vote's gain in $\Fmax$ ($10^{-3}$) per SOD model, raw and at equal per-image quality of the SOD map. "
           r"Per image, the gain is the vote's $F$ minus the SOD map's $F$, each at the threshold of its own $\Fmax$, "
           r"so that its mean over the images is the gain of Fig.~\ref{m-fig:gain_strength} of the paper. "
           r"``Equal quality'' fits, per benchmark and pooled over the seven models, the per-image gain with one "
           r"term per model and one per bin of the SOD map's per-image $F$ (bins at .5, .7, .8, .9, and .95), and "
           r"gives each model's predicted gain over the pooled distribution of the bins, with its 95\% bootstrap "
           r"interval over images. Top block: the three older, weaker models.")
    lines = [r"\begin{table*}[t]", r"\caption{" + cap + "}", r"\label{tab:suppl_gain_quality}", r"\centering",
             r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
             r"\begin{tabular}{@{}l" + "cc" * len(DS) + "@{}}", r"\toprule", hdr, cm, sub, r"\midrule"] \
        + rows + [r"\botrule", r"\end{tabular}", "}", r"\end{table*}"]
    (Path(args.paper) / "tables" / "suppl_gain_quality.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote suppl_gain_quality.tex")


if __name__ == "__main__":
    main()
