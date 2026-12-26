"""Dec 26 (reviews dec26 items 1, 2, 4): the paper's main table (tables/main.tex) and the supplement's full measure table
(tables/suppl_measures.tex) from results/dec26_measures/measures.json (scripts/dec26_measures.py).

Main table: for SelfReformer and Samba on the five benchmarks, every output binarized at its validation threshold (the
vote and SAM's mask are binary; the SOD map, dense CRF and the heads at the threshold from MSOD + MSRA-B1K, the
<row>bin twins of dec26_measures.py), scored by F, weighted F (wF) and mean E, each as the gain over the SOD map
binarized the same way; and F^max of the soft outputs, as the gain over the soft SOD map. Rows: dense CRF and, with our
prompt and the box prompt, SAM's most confident mask, the vote and the head (heads: means of three runs). $^{*}$: the
paired 95% bootstrap interval over images excludes zero.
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
GAIN_MEAS = [("Ftune", r"$F$"), ("wF", r"$F^{w}_{\beta}$"), ("Emean", r"$E^{m}$"), ("Fmax", r"$\Fmax$, soft")]


def num(x, signed=False):
    if x is None:
        return "--"
    s = f"{x:+.3f}" if signed else f"{x:.3f}"
    if signed:
        if abs(x) < 5e-4:
            return ".000"
        return ("$-$" if s[0] == "-" else "$+$") + s[2:]
    return s[1:] if s.startswith("0") else s


BIN = {"crf": "crfbin", "head": "headbin", "head_p2": "head_p2bin"}


def gain(sm, ds, row, meas):
    key = f"{row}-sod" if meas == "Fmax" else f"{BIN.get(row, row)}-sodbin"
    d = R[sm]["datasets"][ds]["diff"].get(key, {}).get(meas)
    if d is None:
        return "--"
    mean, lo, hi = d
    if meas == "MAE":
        mean, lo, hi = -mean, -hi, -lo
    return num(mean, True) + ("$^{*}$" if lo > 0 or hi < 0 else "")


def main_table():
    rows = []
    for row, meas, lab in (("sodbin", "Ftune", r"$F$"), ("sodbin", "wF", r"$F^{w}_{\beta}$"),
                           ("sodbin", "Emean", r"$E^{m}$"), ("sod", "Fmax", r"$\Fmax$, soft")):
        rows.append((r"\multirow{4}{*}{SOD map}" if meas == "Ftune" else "") + " & " + lab + " & "
                    + " & ".join(num(R[sm]["datasets"][ds]["rows"][row][meas]) for sm, _ in SODS for ds in SETS) + r" \\")
    rows.append(r"\midrule")
    rows.append(r"\multicolumn{12}{@{}l}{\emph{Gain over the SOD map, binarized as the output, soft for $\Fmax$}} \\")
    for k, (row, name) in enumerate(METHODS):
        for j, (meas, lab) in enumerate(GAIN_MEAS):
            first = (r"\multirow{4}{*}{\shortstack[l]{" + name.replace(", ", r",\\") + "}}") if j == 0 else ""
            rows.append(first + " & " + lab + " & " + " & ".join(gain(sm, ds, row, meas) for sm, _ in SODS for ds in SETS)
                        + r" \\")
        if k < len(METHODS) - 1:
            rows.append(r"\midrule")
    cap = (r"What a frozen SAM adds to the earlier SelfReformer~\cite{yun2022selfreformer} and the strong "
           r"Samba~\cite{he2025samba} on the five benchmarks under the first protocol, with our prompt and with the box "
           r"prompt (Sect.~\ref{sec:inputs}). Every output is binarized at the threshold that maximizes its mean $F$ on "
           r"the validation images MSOD and MSRA-B1K (the vote and SAM's mask are binary already) and scored by $F$, our "
           r"primary measure, the weighted $F$-measure $F^{w}_{\beta}$~\cite{margolin2014evaluate}, and the mean "
           r"E-measure $E^{m}$~\cite{fan2018enhanced}. The last row of each block gives $\Fmax$ of the soft outputs, "
           r"the field's measure, which picks each soft map's threshold on the test images. First block, the SOD map's "
           r"values. Below, each method's gain over the SOD map, binarized in the same way or soft for $\Fmax$. The heads "
           r"are means of three runs. $^{*}$, the paired 95\% bootstrap interval over images excludes zero (not "
           r"corrected). The vote is tuned and the head trained on images disjoint from the benchmarks and unseen by the "
           r"SOD models, but the design choices were made on the benchmarks. PASCAL-S keeps its five images with an empty "
           r"ground truth ($F = 0$). Table~\ref{tab:suppl_measures} gives every value, also of the soft maps, "
           r"$S_{\alpha}$, $\MAE$, and Samba's published values.")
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
    # every output binarized at its validation threshold (binary outputs as they are) under six measures, then F^max of
    # the soft output; max E is left out (its per-image maxima, averaged, are not the usual maximum of the mean curve)
    meas = [("Ftune", r"$F$ $\uparrow$"), ("wF", r"$F^{w}_{\beta} \uparrow$"), ("Emean", r"$E^{m} \uparrow$"),
            ("S", r"$S_{\alpha} \uparrow$"), ("MAE", r"$\MAE \downarrow$")]
    rows = []
    allm = [("sod", "SOD map")] + METHODS
    for k, (row, name) in enumerate(allm):
        b = "sodbin" if row == "sod" else BIN.get(row, row)
        for j, (m, lab) in enumerate(meas + [("Fmax", r"$\Fmax$, soft $\uparrow$")]):
            r_ = row if m == "Fmax" else b
            first = (r"\multirow{6}{*}{\shortstack[l]{" + name.replace(", ", r",\\") + "}}") if j == 0 else ""
            rows.append(first + " & " + lab + " & " + " & ".join(
                num(R[sm]["datasets"][ds]["rows"][r_][m]) for sm, _ in SODS for ds in SETS) + r" \\")
        rows.append(r"\midrule")
    for m, lab in (("Fmax", r"$\Fmax$"), ("S", r"$S_{\alpha}$")):
        rows.append((r"\multirow{2}{*}{\shortstack[l]{Samba,\\published}}" if m == "Fmax" else "") + " & " + lab
                    + r" (soft) & " + " & ".join(["--"] * 5 + [num(PUB[ds][m]) for ds in SETS]) + r" \\")
    rows.append(r"Samba, ours & $S_{\alpha}$ (soft) & " + " & ".join(
        ["--"] * 5 + [num(R["samba"]["datasets"][ds]["rows"]["sod"]["S"]) for ds in SETS]) + r" \\")
    cap = (r"The main table's methods under the usual SOD measures (Sects.~\ref{sec:suppl_eval} "
           r"and~\ref{sec:suppl_sodmeasures}), absolute values. Every output is binarized at its threshold from MSOD and "
           r"MSRA-B1K (the vote and SAM's masks are binary already) and scored by $F$, the weighted $F$-measure, the mean "
           r"E-measure, $S_{\alpha}$, and $\MAE$, and the last row of each block gives $\Fmax$ of the "
           r"soft output. Heads, means of three runs. Last rows, Samba's soft map as published (Table~1 "
           r"of~\cite{he2025samba}), computed with another toolbox and its conventions.")
    body = "\n".join([r"\begin{table*}[p]", r"\caption{" + cap + "}", r"\label{tab:suppl_measures}", r"\centering",
                      r"\scriptsize", r"\setlength{\tabcolsep}{2.2pt}", r"\renewcommand{\arraystretch}{0.95}",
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
