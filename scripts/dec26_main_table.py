"""Dec 26 (reviews dec26 items 1, 2, 4): the paper's main table (tables/main.tex) and the supplement's full measure table
(tables/suppl_measures.tex) from results/dec26_measures/measures.json (scripts/dec26_measures.py).

Main table: for SelfReformer and Samba on the five benchmarks, the SOD map's F at validation thresholds and F^max, then
each method's gain over the SOD map under F at validation thresholds (Ftune), F^max, weighted F (wF) and mean E, for
dense CRF and, with our prompt and the box prompt, SAM's most confident mask, the vote and the head (heads: means of
three runs). $^{*}$: the paired 95% bootstrap interval over images excludes zero.
Supplement: the absolute values of every row under all eight measures, with Samba's published values (S, max F, max E;
results/samba_published.json) for comparison.

  python -I scripts/dec26_main_table.py <paper dir>
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = Path(sys.argv[1])
R = json.loads((ROOT / "results" / "dec26_measures" / "measures.json").read_text())["models"]
PUB = json.loads((ROOT / "results" / "samba_published.json").read_text())
SETS = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
SHORT = ["DUTS", "ECSSD", "OMRON", "PASCAL", "HKU"]
SODS = [("selfreformer", "SelfReformer"), ("samba", "Samba")]
METHODS = [("crf", "Dense CRF"), ("sam", "SAM's mask, our prompt"), ("sam_p2", "SAM's mask, box prompt"),
           ("vote", "Vote, our prompt"), ("vote_p2", "Vote, box prompt"), ("head", "Head, our prompt"),
           ("head_p2", "Head, box prompt")]
GAIN_MEAS = [("Ftune", r"$F$, val."), ("Fmax", r"$\Fmax$"), ("wF", r"$F^{w}_{\beta}$"), ("Emean", r"$E^{m}$")]


def num(x, signed=False):
    if x is None:
        return "--"
    s = f"{x:+.3f}" if signed else f"{x:.3f}"
    if signed:
        if abs(x) < 5e-4:
            return ".000"
        return ("$-$" if s[0] == "-" else "$+$") + s[2:]
    return s[1:] if s.startswith("0") else s


def gain(sm, ds, row, meas):
    d = R[sm]["datasets"][ds]["diff"].get(f"{row}-sod", {}).get(meas)
    if d is None:
        return "--"
    mean, lo, hi = d
    if meas == "MAE":
        mean, lo, hi = -mean, -hi, -lo
    return num(mean, True) + ("$^{*}$" if lo > 0 or hi < 0 else "")


def main_table():
    rows = []
    for meas, lab in (("Ftune", r"$F$, val."), ("Fmax", r"$\Fmax$")):
        rows.append(r"SOD map & " + lab + " & " + " & ".join(
            num(R[sm]["datasets"][ds]["rows"]["sod"][meas]) for sm, _ in SODS for ds in SETS) + r" \\")
    rows.append(r"\midrule")
    rows.append(r"\multicolumn{12}{@{}l}{\emph{Gain over the SOD map}} \\")
    for k, (row, name) in enumerate(METHODS):
        for j, (meas, lab) in enumerate(GAIN_MEAS):
            first = (r"\multirow{4}{*}{\shortstack[l]{" + name.replace(", ", r",\\") + "}}") if j == 0 else ""
            rows.append(first + " & " + lab + " & " + " & ".join(gain(sm, ds, row, meas) for sm, _ in SODS for ds in SETS)
                        + r" \\")
        if k < len(METHODS) - 1:
            rows.append(r"\midrule")
    cap = (r"What a frozen SAM adds to the earlier SelfReformer~\cite{yun2022selfreformer} and the strong "
           r"Samba~\cite{he2025samba} on the five benchmarks under the first protocol, with our prompt and with the box "
           r"prompt (Sect.~\ref{sec:inputs}). First two rows, the SOD map's $F$ with its threshold chosen on the validation "
           r"images MSOD and MSRA-B1K (val.), our primary measure, and its $\Fmax$, the field's. Below, each method's gain "
           r"over the SOD map under these two, the weighted $F$-measure $F^{w}_{\beta}$~\cite{margolin2014evaluate}, and "
           r"the mean E-measure $E^{m}$~\cite{fan2018enhanced}. The vote and SAM's mask are binary, so they score the "
           r"same under $F$ at any threshold. The heads are means of three runs. $^{*}$, the paired 95\% bootstrap "
           r"interval over images excludes zero (not corrected). The vote is tuned and the head trained on images "
           r"disjoint from the benchmarks and unseen by the SOD models, but the design choices were made on the "
           r"benchmarks. PASCAL-S keeps its five images with an empty ground truth ($F = 0$). Table~\ref{tab:suppl_measures} "
           r"gives every value, $S_{\alpha}$, $\MAE$, and Samba's published values.")
    body = "\n".join([r"\begin{table*}[t]", r"\caption{" + cap + "}", r"\label{tab:main}", r"\label{tab:main_selfreformer}",
                      r"\label{tab:main_samba}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.2pt}",
                      r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}llccccc@{\hspace{6pt}}ccccc@{}}",
                      r"\toprule", r" & & \multicolumn{5}{c}{SelfReformer} & \multicolumn{5}{c}{Samba} \\",
                      r"\cmidrule(lr){3-7}\cmidrule(l){8-12}",
                      r"Method & Measure & " + " & ".join(SHORT * 2) + r" \\", r"\midrule"] + rows +
                     [r"\botrule", r"\end{tabular}\end{adjustbox}", r"\end{table*}", ""])
    (PAPER / "tables" / "main.tex").write_text(body, encoding="utf-8")
    return body


def suppl_table():
    meas = [("Ftune", r"$F$, val. $\uparrow$"), ("Fmax", r"$\Fmax \uparrow$"), ("wF", r"$F^{w}_{\beta} \uparrow$"),
            ("Emean", r"$E^{m} \uparrow$"), ("Emax", r"$E^{x} \uparrow$"), ("Eadp", r"$E_{s} \uparrow$"),
            ("S", r"$S_{\alpha} \uparrow$"), ("MAE", r"$\MAE \downarrow$")]
    rows = []
    allm = [("sod", "SOD map")] + METHODS
    for k, (row, name) in enumerate(allm):
        for j, (m, lab) in enumerate(meas):
            first = (r"\multirow{8}{*}{\shortstack[l]{" + name.replace(", ", r",\\") + "}}") if j == 0 else ""
            rows.append(first + " & " + lab + " & " + " & ".join(
                num(R[sm]["datasets"][ds]["rows"][row][m]) for sm, _ in SODS for ds in SETS) + r" \\")
        rows.append(r"\midrule")
    for m, lab in (("Fmax", r"$\Fmax$"), ("Emax", r"$E^{x}$"), ("S", r"$S_{\alpha}$")):
        rows.append((r"\multirow{3}{*}{\shortstack[l]{Samba,\\published}}" if m == "Fmax" else "") + " & " + lab + " & "
                    + " & ".join(["--"] * 5 + [num(PUB[ds][m]) for ds in SETS]) + r" \\")
    cap = (r"The main table's methods under eight measures (Sect.~\ref{sec:suppl_eval}), absolute values. $F$, val., "
           r"each map binarized at its threshold from MSOD and MSRA-B1K. $E^{m}$, $E^{x}$, and $E_{s}$, the mean, the "
           r"maximum, and the adaptive E-measure. Heads, means of three runs. Last rows, Samba's values as published "
           r"(Table~1 of~\cite{he2025samba}), computed with another toolbox and its conventions.")
    body = "\n".join([r"\begin{table*}[p]", r"\caption{" + cap + "}", r"\label{tab:suppl_measures}", r"\centering",
                      r"\scriptsize", r"\setlength{\tabcolsep}{2.2pt}",
                      r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}llccccc@{\hspace{6pt}}ccccc@{}}",
                      r"\toprule", r" & & \multicolumn{5}{c}{SelfReformer} & \multicolumn{5}{c}{Samba} \\",
                      r"\cmidrule(lr){3-7}\cmidrule(l){8-12}",
                      r"Method & Measure & " + " & ".join(SHORT * 2) + r" \\", r"\midrule"] + rows +
                     [r"\botrule", r"\end{tabular}\end{adjustbox}", r"\end{table*}", ""])
    (PAPER / "tables" / "suppl_measures.tex").write_text(body, encoding="utf-8")
    return body


if __name__ == "__main__":
    print(main_table())
    print(suppl_table())
