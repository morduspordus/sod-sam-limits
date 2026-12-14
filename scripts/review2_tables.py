"""LaTeX tables of the Dec 8 analyses (outline at comparable thresholds, two-lab agreement, error far from the contour
with the oracle's recovery), written to <paper>/tables/.

  python -I scripts/review2_tables.py --paper ../../../Papers/VisualComputer2026
"""
import argparse
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1] / "results"
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
SHORT = {"DUTS-TE": "DUTS-TE", "ECSSD": "ECSSD", "DUT-OMRON": "OMRON", "PASCAL-S": "PASCAL", "HKU-IS": "HKU-IS"}
NAMES = {"samba": "Samba", "selfreformer": "SelfReformer"}


def f3(x):
    return f"{x:.3f}"[1:] if x < 1 else f"{x:.3f}"


def sg(x):
    """Signed difference in the paper's style: +.045, $-$.008."""
    s = f"{abs(x):.3f}"[1:]
    if s == ".000":
        return s
    return ("+" if x >= 0 else "$-$") + s


def bold_max(vals):
    """Bold every entry whose printed (rounded) value equals the largest printed value, so ties are all bold."""
    m = max(f3(v) for v in vals)
    return [("\\textbf{" + f3(v) + "}") if f3(v) == m else f3(v) for v in vals]


def fit(lines):
    """Scale the tabular to the text width (only shrinks: \\resizebox to \\linewidth of a too-wide table)."""
    i = next(k for k, l in enumerate(lines) if l.startswith(r"\begin{tabular}"))
    j = next(k for k, l in enumerate(lines) if l.startswith(r"\end{tabular}"))
    return lines[:i] + [r"\resizebox{\linewidth}{!}{%"] + lines[i:j + 1] + ["}"] + lines[j + 1:]


def outline(paper):
    rep = {m: json.loads((RES / "review2" / f"report_{m}.json").read_text()) for m in NAMES}
    ci = json.loads((RES / "review2" / "outline_ci.json").read_text())       # scripts/outline_ci.py
    lines = [r"\begin{table*}[t]",
             r"\caption{The outline at comparable thresholds: trimap IoU within 5 pixels of the ground-truth contour (tIoU) and boundary F-measure with a 3-pixel tolerance (BF). The SOD map is binarized at its exact $\Fmax$ threshold (as $\Fmax$ scores it), at one half, and at the threshold that maximizes each measure on the tuning images. SAM is its most confident mask for the SOD map prompt (SAM's own threshold), the probability map of that mask, and the mean of its three probability maps, the last two binarized at the threshold that maximizes each measure on the tuning images. The fusion head is binarized the same way. The best value in each column and block is in bold. The last row of each block is the paired difference between SAM's mean probability map and the SOD map, both at their tuned thresholds. $^{*}$ marks a 95\% bootstrap interval over images that excludes zero (the intervals are in Table~\ref{tab:suppl_outline_ci}).}",
             r"\label{tab:outline}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{@{}ll" + "cc" * len(BENCH) + "@{}}", r"\toprule",
             " & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{SHORT[d]}}}" for d in BENCH) + r" \\",
             "".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(BENCH))),
             "SOD model & Map & " + " & ".join(["tIoU & BF"] * len(BENCH)) + r" \\", r"\midrule"]
    for m, name in NAMES.items():
        rows = []
        for label, get in (("SOD map, $\\Fmax$ threshold", lambda b, k: b["sod"][k]["fmax_thr"]),
                           ("SOD map, threshold 1/2", lambda b, k: b["sod"][k]["t128"]),
                           ("SOD map, tuned thr.", lambda b, k: b["sod"][k]["tuned"]),
                           ("SAM, most confident mask", lambda b, k: b["sam_conf"][k]["binary"]),
                           ("SAM, its prob., tuned thr.", lambda b, k: b["sam_p1"][k]["tuned"]),
                           ("SAM, mean prob., tuned thr.", lambda b, k: b["sam_pmean"][k]["tuned"]),
                           ("Tuned vote", lambda b, k: b["gc"][k]["binary"]),
                           ("Fusion head", lambda b, k: b["head"][k]["tuned"])):
            rows.append((label, [get(rep[m][d]["boundary"], k) for d in BENCH for k in ("tiou5", "bf")]))
        cols = list(zip(*[r[1] for r in rows]))
        boldcols = [bold_max(c) for c in cols]
        n_rows = len(rows) + 1
        for i, (label, _) in enumerate(rows):
            first = f"\\multirow{{{n_rows}}}{{*}}{{{name}}}" if i == 0 else ""
            lines.append(f"{first} & {label} & " + " & ".join(bc[i] for bc in boldcols) + r" \\")
        diffs = []
        for d in BENCH:
            for k in ("tiou5", "bf"):
                v = ci[m][d][k]["pmean_tuned-sod_tuned"]
                # the table's tuned rows and the interval script must agree on the means
                assert abs(v["mean"] - (rep[m][d]["boundary"]["sam_pmean"][k]["tuned"]
                                        - rep[m][d]["boundary"]["sod"][k]["tuned"])) < 1e-9, (m, d, k)
                diffs.append(sg(v["mean"]) + ("$^{*}$" if v["ci"][0] > 0 or v["ci"][1] < 0 else ""))
        lines.append(r" & {\scriptsize Mean prob.\ $-$ SOD map, tuned} & " + " & ".join(diffs) + r" \\")
        lines.append(r"\midrule" if m != list(NAMES)[-1] else r"\botrule")
    lines += [r"\end{tabular}", r"\end{table*}"]
    (paper / "tables" / "outline.tex").write_text("\n".join(fit(lines)) + "\n", encoding="utf-8")


def twolab(paper):
    floor = json.loads((RES / "two_lab_floor.json").read_text())                 # two_lab_floor.py
    msra = json.loads((RES / "two_lab_msra.json").read_text())                   # two_lab_msra.py
    msra_rev = json.loads((RES / "two_lab_msra_rev.json").read_text())           # two_lab_msra.py --reverse
    same = "same object (IoU >= .85)"
    d = {"ECSSD": floor[f"ECSSD | {same}"], "MSOD": floor[f"MSOD | {same}"],
         "MSRA-B": msra[same], "MSRA10K": msra_rev[same]}
    assert msra["reference"] == "MSRA-B" and msra_rev["reference"] == "MSRA10K"
    # the MSRA rows take their intervals from the bootstrap of Table S32 (twolab_filter.py, filter .85), so the
    # two tables print the same intervals (the means are identical; two_lab_msra.py ran its own bootstrap)
    filt = json.loads((RES / "twolab_filter.json").read_text())
    for k in ("MSRA-B", "MSRA10K"):
        f = filt[k]["0.85"]
        assert f["n"] == d[k]["n"], (k, f["n"], d[k]["n"])
        for m in ("samba", "selfreformer"):
            for mm in ("tiou5", "bf"):
                assert abs(f[f"{m} {mm}"]["mean"] - d[k][f"{m} diff {mm}"]["mean"]) < 1e-9, (k, m, mm)
                d[k][f"{m} diff {mm}"]["ci"] = f[f"{m} {mm}"]["ci"]
    sets = [("ECSSD", "ECSSD"), ("MSOD", "MSOD"), ("MSRA-B", "MSRA-B"), ("MSRA10K", "MSRA10K")]
    lines = [r"\begin{table*}[t]",
             r"\caption{Agreement of two labs. On images that appear in two datasets, the mask of the other lab and the SOD map at one half are scored against the reference dataset's ground truth, on the images where the other lab's mask agrees with the reference on the object (IoU $\geq .85$; Table~\ref{tab:suppl_twolab_filter} varies this filter). For ECSSD, the other labs are mainly MSOD and MSRA-B (and a few DUTS-TE and PASCAL-S images), for MSOD mainly MSRA-B and ECSSD. An image with two other labs counts once, with their mean. DUTS-TR copies (of HKU-IS images) are left out, since the SOD models were trained on them. The last two rows use the images shared by MSRA-B~\cite{jiang2013drfi} and MSRA10K~\cite{cheng2015msra10k}, with either as the reference, without the images of MSRA1K~\cite{achanta2009frequency}, which carry the same mask in both. $n$: images. The right columns give the paired difference between the SOD map and the other lab's mask, with its 95\% bootstrap interval over images below it. tIoU and BF as in Table~\ref{tab:outline}.}",
             r"\label{tab:twolab}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}lrcccccccc@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{Other lab} & \multicolumn{2}{c}{Samba} & \multicolumn{2}{c}{Samba $-$ other lab}"
             r" & \multicolumn{2}{c}{SelfReformer $-$ other lab} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
             r"Reference & $n$ & tIoU & BF & tIoU & BF & tIoU & BF & tIoU & BF \\", r"\midrule"]
    for label, k in sets:
        r = d[k]
        diffs = [r[f"{m} diff {mm}"] for m in ("samba", "selfreformer") for mm in ("tiou5", "bf")]
        lines.append(f"{label} & {r['n']} & {f3(r['other lab']['tiou5'])} & {f3(r['other lab']['bf'])} & "
                     f"{f3(r['samba sod_t128']['tiou5'])} & {f3(r['samba sod_t128']['bf'])} & "
                     + " & ".join(sg(v["mean"]) for v in diffs) + r" \\")
        lines.append(" & & & & & & " + " & ".join(f"{{\\scriptsize [{sg(v['ci'][0])}, {sg(v['ci'][1])}]}}"
                                                   for v in diffs) + r" \\")
    lines += [r"\botrule", r"\end{tabular}", r"\end{table*}"]
    (paper / "tables" / "twolab.tex").write_text("\n".join(fit(lines)) + "\n", encoding="utf-8")


def suppl_outline_robust(paper):
    """Table 5's comparison under other tolerances and Boundary IoU (scripts/outline_robust.py)."""
    d = json.loads((RES / "review2" / "outline_robust.json").read_text())
    meas = [("BF@1", "BF, 1 px"), ("BF@2", "BF, 2 px"), ("BF@3", "BF, 3 px"), ("BF@5", "BF, 5 px"),
            ("BF@8", "BF, 8 px"), ("tIoU@2", "tIoU, 2 px"), ("tIoU@3", "tIoU, 3 px"), ("tIoU@5", "tIoU, 5 px"),
            ("tIoU@10", "tIoU, 10 px"), ("BIoU@3", "Boundary IoU, 3 px"), ("BIoU@2%", "Boundary IoU, 2\\% diag.")]
    lines = [r"\begin{table*}[t]",
             r"\caption{The outline comparison of Table~5 of the paper under other tolerances and measures: SAM's mean probability map minus the SOD map, both binarized at the thresholds chosen on the tuning images (those for BF for the BF rows, those for tIoU for the others). BF: boundary F-measure with the stated tolerance. tIoU: IoU within the stated distance of the ground-truth contour. Boundary IoU~\cite{cheng2021boundaryiou}: IoU of the inner bands of the stated width of the ground truth and of the mask, symmetric in the two. $^{*}$: the paired 95\% bootstrap interval over images excludes zero. The rows BF, 3 px and tIoU, 5 px are those of Table~5.}",
             r"\label{tab:suppl_outline_robust}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}l" + "c" * (2 * len(BENCH)) + "@{}}", r"\toprule",
             " & " + " & ".join(f"\\multicolumn{{{len(BENCH)}}}{{c}}{{{n}}}" for n in NAMES.values()) + r" \\",
             f"\\cmidrule(lr){{2-{1 + len(BENCH)}}}\\cmidrule(lr){{{2 + len(BENCH)}-{1 + 2 * len(BENCH)}}}",
             "Measure & " + " & ".join(SHORT[b] for _ in NAMES for b in BENCH) + r" \\", r"\midrule"]
    for k, label in meas:
        cells = []
        for m in NAMES:
            for b in BENCH:
                v = d[m][b][k]
                cells.append(sg(v["diff"]) + ("$^{*}$" if v["ci"][0] > 0 or v["ci"][1] < 0 else ""))
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
        if k in ("BF@8", "tIoU@10"):
            lines.append(r"\midrule")
    lines += [r"\botrule", r"\end{tabular}", r"\end{table*}"]
    (paper / "tables" / "suppl_outline_robust.tex").write_text("\n".join(fit(lines)) + "\n", encoding="utf-8")


def suppl_outline_more(paper):
    """Table 5's tuned comparison for two more strong SOD models (review2.py + outline_ci.py --models vscode vstpp)."""
    ci = json.loads((RES / "review2" / "outline_ci_more.json").read_text())
    names = {"vscode": "VSCode-S", "vstpp": "VST++-B"}
    lines = [r"\begin{table*}[t]",
             r"\caption{The outline comparison of Table~5 of the paper for two more strong SOD models. The SOD map and SAM's mean probability map (zoom-in prompt) are binarized at the thresholds that maximize each measure on the tuning images. Entries: SOD map / SAM's map, and below them their paired difference (SAM $-$ SOD) with its 95\% bootstrap interval over images.}",
             r"\label{tab:suppl_outline_more}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{@{}ll" + "c" * len(BENCH) + "@{}}", r"\toprule",
             "SOD model & Measure & " + " & ".join(BENCH) + r" \\", r"\midrule"]
    for m, name in names.items():
        for i, (k, mname) in enumerate((("tiou5", "tIoU"), ("bf", "BF"))):
            first = f"\\multirow{{4}}{{*}}{{{name}}}" if i == 0 else ""
            vals = [ci[m][b][k] for b in BENCH]
            lines.append(f"{first} & {mname} & " + " & ".join(f"{f3(v['sod_tuned'])} / {f3(v['sam_pmean_tuned'])}"
                                                            for v in vals) + r" \\")
            lines.append(" & & " + " & ".join(
                f"{sg(v['pmean_tuned-sod_tuned']['mean'])} [{sg(v['pmean_tuned-sod_tuned']['ci'][0])}, "
                f"{sg(v['pmean_tuned-sod_tuned']['ci'][1])}]" for v in vals) + r" \\")
        if m == "vscode":
            lines.append(r"\midrule")
    lines += [r"\botrule", r"\end{tabular}", r"\end{table*}"]
    (paper / "tables" / "suppl_outline_more.tex").write_text("\n".join(fit(lines)) + "\n", encoding="utf-8")


def suppl_twolab_filter(paper):
    """The MSRA two-lab differences as a function of the agreement filter (scripts/twolab_filter.py)."""
    d = json.loads((RES / "twolab_filter.json").read_text())
    keys = ["all", "0.75", "0.80", "0.85", "0.90", "0.95"]
    lines = [r"\begin{table*}[t]",
             r"\caption{The two-lab comparison of Table~6 of the paper on the images shared by MSRA-B and MSRA10K, as a function of the filter on the agreement of the two labs (IoU of the other lab's mask with the reference). Paired difference of the SOD map at one half and the other lab's mask, with 95\% bootstrap intervals over images. The filter selects on the other lab's agreement with the reference, so a stricter filter favors the other lab and no filter disfavors it.}",
             r"\label{tab:suppl_twolab_filter}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{@{}llr" + "cccc" + "@{}}", r"\toprule",
             r"Reference & IoU $\geq$ & $n$ & Samba, tIoU & Samba, BF & SelfReformer, tIoU & SelfReformer, BF \\",
             r"\midrule"]
    for ref in ("MSRA-B", "MSRA10K"):
        for i, k in enumerate(keys):
            r = d[ref][k]
            cells = [f"{sg(r[c]['mean'])} [{sg(r[c]['ci'][0])}, {sg(r[c]['ci'][1])}]"
                     for c in ("samba tiou5", "samba bf", "selfreformer tiou5", "selfreformer bf")]
            first = f"\\multirow{{{len(keys)}}}{{*}}{{{ref}}}" if i == 0 else ""
            lines.append(f"{first} & {'--' if k == 'all' else k[1:]} & {r['n']} & " + " & ".join(cells) + r" \\")
        if ref == "MSRA-B":
            lines.append(r"\midrule")
    lines += [r"\botrule", r"\end{tabular}", r"\end{table*}"]
    (paper / "tables" / "suppl_twolab_filter.tex").write_text("\n".join(fit(lines)) + "\n", encoding="utf-8")


def far(paper):
    models = ["selfreformer", "samba", "mdsam", "vscode", "vstpp"]
    rob = {m: json.loads((RES / "error_robust" / f"{m}_all5.json").read_text()) for m in models}
    rep = {m: json.loads((RES / "review2" / f"report_{m}.json").read_text()) for m in NAMES}
    lines = [r"\begin{table}[t]",
             r"\caption{Where the error lies, by the distance $d$ to the ground-truth contour. Top: share (\%) of the wrong pixels of the SOD masks (threshold 1/2) with $d \leq 10$ pixels, as the range over five SOD models (SelfReformer, Samba, MDSAM, VSCode, VST++), with our maps of the last three (Table~\ref{tab:suppl_partc}). Table~\ref{tab:suppl_err_robust} uses their released maps, and its shares differ by up to a point. Second row: the boundary type's share (\%) of the loss, weighted as in Table~7 of the paper, as the range over the same five models. Below, per SOD model: the share (\%) of the loss $1 - F$ of the SOD mask (at its $\Fmax$ threshold, so the rows use a different threshold than the top row) in each band, and the share of that loss that two oracles recover. The oracle picks per image the best of the SOD mask and SAM's three masks, and its gain is split by band (the bands' parts add up to the total within 5\%). The band oracle substitutes the best of SAM's masks only inside the band and keeps the SOD mask elsewhere, an upper bound for refining that band alone. Distances are to the nearest ground-truth pixel of the other label.}",
             r"\label{tab:far}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}ll" + "c" * len(BENCH) + "@{}}", r"\toprule",
             " & & " + " & ".join(SHORT[b] for b in BENCH) + r" \\", r"\midrule"]
    near = []
    for b in BENCH:
        v = [100 * rob[m][b]["pixel"]["<=10px"]["pooled"] for m in models]
        near.append(f"{min(v):.0f}--{max(v):.0f}")
    lines.append(r"\multicolumn{2}{@{}l}{Wrong pixels with $d \leq 10$ (5 models)} & " + " & ".join(near) + r" \\")
    # the boundary type's share of the loss (Table 7 of the paper's weighting), range over the same five models
    bnd = []
    for b in BENCH:
        v = []
        for m in models:
            loss = rob[m][b]["image"]["loss"]
            v.append(100 * loss["boundary"] / sum(loss.values()))
        bnd.append(f"{min(v):.0f}--{max(v):.0f}")
    lines.append(r"\multicolumn{2}{@{}l}{Boundary type, share of the loss (5 models)} & " + " & ".join(bnd) + r" \\")
    bands = (("$d \\leq 3$", [0]), ("$3 < d \\leq 10$", [1, 2]), ("$d > 10$", [3]))
    for m, name in NAMES.items():
        lines.append(r"\midrule")
        for i, (lab, sl) in enumerate(bands):
            loss = [100 * sum(rep[m][b]["oracle_band"]["loss_share"][j] for j in sl) for b in BENCH]
            first = f"\\multirow{{9}}{{*}}{{{name}}}" if i == 0 else ""
            lines.append(f"{first} & loss, {lab} & " + " & ".join(f"{x:.0f}" for x in loss) + r" \\")
        for lab, sl in bands:
            rec = []
            for b in BENCH:
                ob = rep[m][b]["oracle_band"]
                rec.append(100 * sum(ob["gain"][j] for j in sl) / max(sum(ob["loss"][j] for j in sl), 1e-12))
            lines.append(f" & oracle recovers, {lab} & " + " & ".join(f"{x:.0f}" for x in rec) + r" \\")
        for lab, sl in bands:          # each band's own best mask; for 3-10 px, the two sub-bands' bounds added
            rec = []
            for b in BENCH:
                ob = rep[m][b]["oracle_band"]
                rec.append(100 * sum(ob["band_oracle_gain"][j] for j in sl) / max(sum(ob["loss"][j] for j in sl), 1e-12))
            lines.append(f" & band oracle recovers, {lab} & " + " & ".join(f"{x:.0f}" for x in rec) + r" \\")
    lines += [r"\botrule", r"\end{tabular}", r"\end{table}"]
    (paper / "tables" / "far.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def suppl_head_outline(paper):
    rep = json.loads((RES / "review2" / "report_samba.json").read_text())
    h = json.loads((RES / "review2" / "head_outline_samba.json").read_text())
    rows = [("Samba map, threshold 1/2", [rep[b]["boundary"]["sod"][k]["t128"] for b in BENCH for k in ("tiou5", "bf")])]
    for v, lab in (("hz", "fusion head"), ("hz_nosam", "head without SAM's inputs"), ("hz_noimg", "head without the image"),
                   ("hz_nosod", "head without the SOD map")):
        rows.append((lab, [h[v][k][b] for b in BENCH for k in ("tiou5", "bf")]))
    lines = [r"\begin{table*}[t]",
             r"\caption{Does the fusion head's better outline for Samba come from SAM? Trimap IoU (tIoU) and boundary F-measure (BF) as in Table~5 of the paper. Each head is binarized at the threshold that maximizes the measure on the tuning images (MSOD + MSRA-B1K). The heads are the first training runs.}",
             r"\label{tab:suppl_head_outline}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{@{}l" + "cc" * len(BENCH) + "@{}}", r"\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{SHORT[d]}}}" for d in BENCH) + r" \\",
             "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(BENCH))),
             "Map & " + " & ".join(["tIoU & BF"] * len(BENCH)) + r" \\", r"\midrule"]
    for lab, vals in rows:
        lines.append(f"{lab} & " + " & ".join(f3(v) for v in vals) + r" \\")
    lines += [r"\botrule", r"\end{tabular}", r"\end{table*}"]
    (paper / "tables" / "suppl_head_outline.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def suppl_oracle_types(paper):
    rep = {m: json.loads((RES / "review2" / f"report_{m}.json").read_text()) for m in NAMES}
    lines = [r"\begin{table*}[t]",
             r"\caption{The one-candidate oracle (the best of the SOD mask at its $\Fmax$ threshold and SAM's three masks, per image) by the error type of the SOD map (Sect.~5.2 of the paper). Rec.: share (\%) of the type's loss that the oracle recovers. SAM: share (\%) of the type's images on which one of SAM's three masks matches the ground truth (IoU $\geq .85$). Bottom: SAM's three masks, sorted by area. Share (\%) of the images whose middle mask is at least twice as large as the smallest, and whose largest is at least twice as large as the middle one, and the median area ratios.}",
             r"\label{tab:suppl_oracle_types}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{@{}ll" + "cc" * len(BENCH) + "@{}}", r"\toprule",
             " & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{SHORT[d]}}}" for d in BENCH) + r" \\",
             "".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(BENCH))),
             "SOD model & Type & " + " & ".join(["Rec. & SAM"] * len(BENCH)) + r" \\", r"\midrule"]
    types = ["boundary", "part/whole", "extent", "other object", "mixed"]
    for m, name in NAMES.items():
        for i, t in enumerate(types + ["all images"]):
            vals = []
            for b in BENCH:
                if t == "all images":
                    vals += [f"{100 * rep[m][b]['oracle_recovered_all']:.0f}", ""]
                else:
                    v = rep[m][b]["oracle_by_type"].get(t)
                    vals += [f"{100 * v['recovered']:.0f}", f"{100 * v['sam_iou85']:.0f}"] if v else ["--", "--"]
            first = f"\\multirow{{6}}{{*}}{{{name}}}" if i == 0 else ""
            lines.append(f"{first} & {t} & " + " & ".join(vals) + r" \\")
        lines.append(r"\midrule")
    for m, name in NAMES.items():
        r = [rep[m][b]["sam_ratio"] for b in BENCH]
        lines.append(f"{name} & middle $\\geq 2\\times$ smallest & " + " & ".join(
            f"\\multicolumn{{2}}{{c}}{{{100 * x['share_ge2'][0]:.0f} (median {x['q50'][0]:.2f})}}" for x in r) + r" \\")
        lines.append(f" & largest $\\geq 2\\times$ middle & " + " & ".join(
            f"\\multicolumn{{2}}{{c}}{{{100 * x['share_ge2'][1]:.0f} (median {x['q50'][1]:.2f})}}" for x in r) + r" \\")
    lines += [r"\botrule", r"\end{tabular}", r"\end{table*}"]
    (paper / "tables" / "suppl_oracle_types.tex").write_text("\n".join(fit(lines)) + "\n", encoding="utf-8")


def suppl_ambiguity(paper):
    d = json.loads((RES / "multi_answer" / "nulls.json").read_text())
    pm = {"samba": "Samba", "selfreformer": "SelfReformer", "mdsam": "MDSAM", "vscode": "VSCode", "vstpp": "VST++",
          "birefnet": "BiRefNet"}
    pct = lambda x: f"{100 * x:.0f}"
    pp = lambda x: ("+" if x >= 0 else "$-$") + f"{abs(100 * x):.0f}"
    # table 1: fixations and PASCAL-S agreement, with both chance levels
    lines = [r"\begin{table*}[t]",
             r"\caption{Added regions against chance (Sect.~5.5 of the paper). Fixations: DUT-OMRON images of the part/whole type with the larger model mask, the share (\%) whose added region holds at least one fixation, the same region moved to random positions in the image (background), and rotated about the ground truth's centroid (same distance to the object), with the difference real $-$ same distance in points and its 95\% bootstrap interval over images. Agreement: PASCAL-S, the mean share (\%) of the added pixels in segments chosen by at least 3 of 12 subjects, real / same distance, with the number of images, by the error type of the model. Only images where both chance levels exist are counted.}",
             r"\label{tab:suppl_ambiguity}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
             r" & \multicolumn{5}{c}{Fixations (DUT-OMRON)} & \multicolumn{3}{c}{Agreement (PASCAL-S)} \\",
             r"\cmidrule(lr){2-6}\cmidrule(lr){7-9}",
             r"SOD model & real & background & same dist. & difference & $n$ & whole & other object & boundary \\",
             r"\midrule"]
    for m in ["samba", "selfreformer", "birefnet", "mdsam", "vscode", "vstpp"]:
        fx = d["omron_fixation"].get(m)
        ag = d["pascal_agreement"].get(m, {})
        cell = lambda v: f"{pct(v['real'])} / {pct(v['null_ring'])} ({v['n']})" if v else "--"
        if fx:
            c = fx["ci_real_minus_ring"]
            frow = [pct(fx["real"]), pct(fx["null"]), pct(fx["null_ring"]),
                    f"{pp(c[0])} [{pp(c[1])}, {pp(c[2])}]", str(fx["n"])]
        else:
            frow = ["--"] * 5
        lines.append(" & ".join([pm[m]] + frow + [cell(ag.get("whole_of_gt")), cell(ag.get("other_object")),
                                                  cell(ag.get("boundary"))]) + r" \\")
    lines += [r"\botrule", r"\end{tabular}", r"\end{table*}"]
    (paper / "tables" / "suppl_ambiguity.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # table 2: multi-answer scores against random answers
    lines = [r"\begin{table*}[t]",
             r"\caption{Multi-answer scores against random answers (PASCAL-S, Sect.~5.5 of the paper). Share (\%) of the $\Fmax$ error explained when answers given by at least the stated share of the subjects are admitted (real, with its 95\% bootstrap interval). Random: every distinct answer is replaced by a random answer that differs from the ground truth by about the same area of segments and keeps its support (mean of three draws). Near: the same, but each segment that the answer adds is replaced by a random segment of about the same size and the same distance to the ground truth (one of the five closest matches, never the answer's own segments, and the added pixels lie a median 63 px from the ground truth, against 65 px for the real answers and 72 px for random). Differences real $-$ random and real $-$ near in points, with paired 95\% bootstrap intervals over images.}",
             r"\label{tab:suppl_multi_null}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{@{}lcccccccccc@{}}", r"\toprule",
             r" & \multicolumn{5}{c}{$\geq \frac14$ of the subjects} & \multicolumn{5}{c}{any subject} \\",
             r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
             r"SOD model & real & random & real $-$ random & near & real $-$ near & real & random & real $-$ random & near & real $-$ near \\",
             r"\midrule"]
    for m in ["samba", "selfreformer", "mdsam", "vscode", "vstpp"]:
        ma = d["multi_answer_pascal"].get(m)
        if not ma:
            continue
        row = [pm[m]]
        for q in (">=0.25", "any"):
            v = ma[q]
            row += [f"{pct(v['explained'])} [{pct(v['ci'][0])}, {pct(v['ci'][1])}]", pct(v["random_answers"]),
                    f"{pp(v['diff'])} [{pp(v['diff_ci'][0])}, {pp(v['diff_ci'][1])}]", pct(v["random_near"]),
                    f"{pp(v['diff_near'])} [{pp(v['diff_near_ci'][0])}, {pp(v['diff_near_ci'][1])}]"]
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\botrule", r"\end{tabular}", r"\end{table*}"]
    (paper / "tables" / "suppl_multi_null.tex").write_text("\n".join(fit(lines)) + "\n", encoding="utf-8")


def suppl_outline_ci(paper):
    """Table 5's paired differences with their bootstrap intervals (scripts/outline_ci.py)."""
    ci = json.loads((RES / "review2" / "outline_ci.json").read_text())
    pairs = (("pmean_tuned-sod_tuned", "(a)"), ("pmean_tuned-sod_t128", "(b)"), ("p1_tuned-sod_tuned", "(c)"))
    lines = [r"\begin{table*}[t]",
             r"\caption{Paired differences of Table~5 of the paper with 95\% bootstrap intervals over images (2000 resamples). (a) SAM's mean probability map minus the SOD map, both at the threshold that maximizes the measure on the tuning images. (b) The same with the SOD map at one half. (c) The probability map of SAM's most confident mask minus the SOD map, both tuned. tIoU: trimap IoU within 5 pixels. BF: boundary F-measure with a 3-pixel tolerance.}",
             r"\label{tab:suppl_outline_ci}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{@{}ll" + "c" * (len(NAMES) * len(pairs)) + "@{}}", r"\toprule",
             " & & " + " & ".join(f"\\multicolumn{{{len(pairs)}}}{{c}}{{{name}}}" for name in NAMES.values()) + r" \\",
             "".join(f"\\cmidrule(lr){{{3 + len(pairs) * i}-{2 + len(pairs) * (i + 1)}}}" for i in range(len(NAMES))),
             "Benchmark & Measure & " + " & ".join(label for _ in NAMES for _, label in pairs) + r" \\", r"\midrule"]
    for j, d in enumerate(BENCH):
        for i, (k, mname) in enumerate((("tiou5", "tIoU"), ("bf", "BF"))):
            first = f"\\multirow{{2}}{{*}}{{{d}}}" if i == 0 else ""
            cells = [ci[m][d][k][key] for m in NAMES for key, _ in pairs]
            lines.append(f"{first} & {mname} & "
                         + " & ".join(f"{sg(v['mean'])} [{sg(v['ci'][0])}, {sg(v['ci'][1])}]" for v in cells) + r" \\")
        if j < len(BENCH) - 1:
            lines.append(r"\midrule")
    lines += [r"\botrule", r"\end{tabular}", r"\end{table*}"]
    (paper / "tables" / "suppl_outline_ci.tex").write_text("\n".join(fit(lines)) + "\n", encoding="utf-8")


def suppl_hr_outline(paper):
    d = json.loads((RES / "review2" / "hr_summary.json").read_text())
    pm = {"birefnet": "BiRefNet", "isnet": "IS-Net", "pgnet": "PGNet"}
    lines = [r"\begin{table*}[t]",
             r"\caption{The outline on the high-resolution test sets (Sect.~5.1 of the paper), at the 1024-pixel working resolution, against the ground truth resized to it. Trimap IoU (tIoU) and boundary F-measure (BF) of the SOD map at one half and at its $\Fmax$ threshold, and of SAM's most confident mask (zoom-in prompt). Right: share (\%) of the SOD mask's loss within 3 pixels of the contour, and the share of that loss that the one-candidate oracle and the band oracle (Table~\ref{m-tab:far} of the paper) recover. The SOD map's $\Fmax$ threshold is the exact one.}",
             r"\label{tab:suppl_hr_outline}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}llccccccccc@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{SOD, 1/2} & \multicolumn{2}{c}{SOD, $\Fmax$ thr.} & \multicolumn{2}{c}{SAM} & \multicolumn{3}{c}{$d \leq 3$} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-11}",
             r"SOD model & Test set & tIoU & BF & tIoU & BF & tIoU & BF & loss & oracle & band oracle \\", r"\midrule"]
    prev = None
    for k, v in d.items():
        m, ds = k.split(" ")
        if prev and prev != m:
            lines.append(r"\midrule")
        prev = m
        lines.append(f"{pm[m]} & {ds.replace('-1k', '')} & " + " & ".join(
            [f3(v['sod5'][0]), f3(v['sod5'][1]), f3(v['sodF'][0]), f3(v['sodF'][1]), f3(v['sam'][0]), f3(v['sam'][1]),
             f"{100 * v['loss'][0]:.0f}", f"{100 * v['rec'][0]:.0f}", f"{100 * v['band_rec'][0]:.0f}"]) + r" \\")
    lines += [r"\botrule", r"\end{tabular}", r"\end{table*}"]
    (paper / "tables" / "suppl_hr_outline.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True)
    args = ap.parse_args()
    paper = Path(args.paper)
    outline(paper)
    twolab(paper)
    far(paper)
    suppl_head_outline(paper)
    suppl_oracle_types(paper)
    suppl_ambiguity(paper)
    suppl_hr_outline(paper)
    suppl_outline_ci(paper)
    suppl_twolab_filter(paper)
    suppl_outline_robust(paper)
    suppl_outline_more(paper)
    print("wrote outline.tex, twolab.tex, far.tex, suppl_head_outline.tex, suppl_oracle_types.tex, suppl_ambiguity.tex")


if __name__ == "__main__":
    main()
