"""Dec 27 (reviews dec26b item 4): supplement tables of the controls at validation thresholds.

  tables/suppl_models_val.tex  the seven SOD models: the vote's gain over the SOD map, each map at its validation
                               threshold, with the share of the per-image oracle's gain (results/dec27_valctrl/models.json)
  tables/suppl_dose_val.tex    the dose-response for Samba's degraded maps at validation thresholds
                               (results/dec27_dose_val/<tag>.json)

  python -I scripts/dec27_val_tables.py <paper dir>
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = Path(sys.argv[1])
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
HDR = r" & DUTS-TE & ECSSD & OMRON & PASCAL & HKU-IS \\"
NAMES = {"selfreformer": "SelfReformer", "u2net": r"U$^2$-Net", "u2netp": r"U$^2$-Netp", "samba": "Samba",
         "mdsam": "MDSAM", "vscode": "VSCode-S", "vstpp": "VST++-B"}


def g(x):
    s = f"{x:+.3f}"
    return ("$-$" if s[0] == "-" else "+") + s[2:]


def star(c):
    return "$^{*}$" if c[0] > 0 or c[1] < 0 else ""


def models():
    d = json.loads((ROOT / "results" / "dec27_valctrl" / "models.json").read_text())
    M = d["models"]
    rows = [r"\multicolumn{6}{@{}l}{\emph{Earlier models}} \\"]
    for grp, ms in (("earlier", ("selfreformer", "u2net", "u2netp")), ("recent", ("samba", "mdsam", "vscode", "vstpp"))):
        if grp == "recent":
            rows.append(r"\multicolumn{6}{@{}l}{\emph{Recent models}} \\")
        for m in ms:
            rows.append(f"{NAMES[m]} (index {d['thresholds'][m]}) & " + " & ".join(
                f"{g(M[m][ds]['gain'])}{star(M[m][ds]['gain_ci'])} ({100 * M[m][ds]['share']:.0f}\\%)" for ds in BENCH)
                        + r" \\")
    perm = d["perm"]
    rows.append(r"\midrule")
    rows.append(r"permutation $p$, gain / share & " + " & ".join(
        f"{perm['gain']['per_benchmark'][ds]['p']:.3f}"[1:] + " / " + f"{perm['share']['per_benchmark'][ds]['p']:.3f}"[1:]
        for ds in BENCH)
                + r" \\")
    cap = (r"The vote's gain over the SOD map for the seven SOD models at validation thresholds, each SOD map binarized at "
           r"the threshold that maximizes its mean $F$ over MSOD and MSRA-B1K (in parentheses after the model, the index "
           r"$k$ of the threshold $255 - k$), and in parentheses the vote's share of the gain of the per-image oracle "
           r"that picks, with the ground truth, the best of the binarized SOD map and SAM's three masks. $^{*}$, the "
           r"paired 95\% bootstrap interval over images excludes zero. Last row, the exact permutation test over the 35 "
           r"ways to call three of the seven models earlier (Sect.~\ref{sec:suppl_modelperm}), one-sided. "
           r"Table~\ref{tab:headroom} gives the same under $\Fmax$.")
    body = [r"\begin{table*}[t]", r"\caption{" + cap + "}", r"\label{tab:suppl_models_val}", r"\centering",
            r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
            r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lccccc@{}}", r"\toprule", HDR, r"\midrule"] + \
        rows + [r"\botrule", r"\end{tabular}\end{adjustbox}", r"\end{table*}", ""]
    (PAPER / "tables" / "suppl_models_val.tex").write_text("\n".join(body), encoding="utf-8")
    return "\n".join(body)


def dose():
    R = ROOT / "results" / "dec27_dose_val"
    M = json.loads((ROOT / "results" / "dec27_valctrl" / "models.json").read_text())["models"]
    rows = ["Samba's own maps & " + " & ".join(g(M["samba"][ds]["gain"]) for ds in BENCH) + r" \\",
            "SelfReformer & " + " & ".join(g(M["selfreformer"][ds]["gain"]) for ds in BENCH) + r" \\"]
    kinds = (("obj", "SAM's automatic masks", ("f050", "", "f150", "f200", "f250")),
             ("col", "color regions", ("f050", "", "f150", "f200", "f250")),
             ("mor", "outline errors", ("f050", "f100", "f150", "f200")))
    dose_of = {"f050": "0.5", "": "1", "f100": "1", "f150": "1.5", "f200": "2", "f250": "2.5"}
    for k, name, lvs in kinds:
        rows.append(r"\multicolumn{6}{@{}l}{\emph{Object-like errors from " + name + r"}} \\" if k != "mor"
                    else r"\multicolumn{6}{@{}l}{\emph{Outline errors}} \\")
        for lv in lvs:
            tag = f"samba_{k}" + (f"_{lv}" if lv else "")
            D = json.loads((R / f"{tag}.json").read_text())["datasets"]
            rows.append(f"dose {dose_of[lv]} & " + " & ".join(g(D[ds]["gain"]) for ds in BENCH) + r" \\")
    cap = (r"The dose-response of Fig.~\ref{m-fig:dose} of the paper at validation thresholds: the gain of the vote, "
           r"retuned on each set of degraded maps, over the degraded Samba map binarized at the threshold that maximizes "
           r"its mean $F$ over MSOD and MSRA-B1K (degraded in the same way). Dose 1 matches SelfReformer's $\Fmax$ on each "
           r"dataset. The vote and SelfReformer's and Samba's own gains are scored in the same way. "
           r"Table~\ref{tab:suppl_dose} gives the same under $\Fmax$.")
    body = [r"\begin{table}[t]", r"\caption{" + cap + "}", r"\label{tab:suppl_dose_val}", r"\centering",
            r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
            r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lccccc@{}}", r"\toprule", HDR, r"\midrule"] + \
        rows + [r"\botrule", r"\end{tabular}\end{adjustbox}", r"\end{table}", ""]
    (PAPER / "tables" / "suppl_dose_val.tex").write_text("\n".join(body), encoding="utf-8")
    return "\n".join(body)


if __name__ == "__main__":
    print(models())
    print(dose())
