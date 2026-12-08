"""LaTeX tables of the Dec 8 analyses (outline at fair thresholds, two-lab agreement, error far from the contour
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


def bold_max(vals):
    m = max(vals)
    return [("\\textbf{" + f3(v) + "}") if abs(v - m) < 5e-4 else f3(v) for v in vals]


def outline(paper):
    rep = {m: json.loads((RES / "review2" / f"report_{m}.json").read_text()) for m in NAMES}
    lines = [r"\begin{table*}[t]",
             r"\caption{The outline at fair thresholds: trimap IoU within 5 pixels of the ground-truth contour (tIoU) and boundary F-measure with a 3-pixel tolerance (BF). The SOD map is binarized at its $\Fmax$ threshold (as $\Fmax$ scores it) and at one half. A threshold chosen for each measure on the tuning images gives the same values within .007. SAM is its most confident mask for the SOD map prompt, and the head is binarized at the threshold chosen on the tuning images. The best value in each column and block is in bold.}",
             r"\label{tab:outline}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{@{}ll" + "cc" * len(BENCH) + "@{}}", r"\toprule",
             " & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{SHORT[d]}}}" for d in BENCH) + r" \\",
             "".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(BENCH))),
             "SOD model & Map & " + " & ".join(["tIoU & BF"] * len(BENCH)) + r" \\", r"\midrule"]
    for m, name in NAMES.items():
        rows = []
        for label, get in (("SOD map, $\\Fmax$ threshold", lambda b, k: b["sod"][k]["fmax_thr"]),
                           ("SOD map, threshold 1/2", lambda b, k: b["sod"][k]["t128"]),
                           ("SAM, most confident mask", lambda b, k: b["sam_conf"][k]["binary"]),
                           ("Tuned vote", lambda b, k: b["gc"][k]["binary"]),
                           ("Fusion head", lambda b, k: b["head"][k]["tuned"])):
            rows.append((label, [get(rep[m][d]["boundary"], k) for d in BENCH for k in ("tiou5", "bf")]))
        cols = list(zip(*[r[1] for r in rows]))
        boldcols = [bold_max(c) for c in cols]
        for i, (label, _) in enumerate(rows):
            first = f"\\multirow{{{len(rows)}}}{{*}}{{{name}}}" if i == 0 else ""
            lines.append(f"{first} & {label} & " + " & ".join(bc[i] for bc in boldcols) + r" \\")
        lines.append(r"\midrule" if m != list(NAMES)[-1] else r"\botrule")
    lines += [r"\end{tabular}", r"\end{table*}"]
    (paper / "tables" / "outline.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def twolab(paper):
    d = json.loads((RES / "two_lab_floor.json").read_text())
    sets = [("ECSSD", "ECSSD | same object (IoU >= .85)"), ("HKU-IS", "HKU-IS | same object (IoU >= .85)"),
            ("MSOD", "MSOD | same object (IoU >= .85)")]
    rows = [("Other lab's mask", "other lab"),
            ("Samba, threshold 1/2", "samba sod_t128"), ("Samba + SAM, most confident mask", "samba sam_conf"),
            ("Samba + tuned vote", "samba gc"),
            ("SelfReformer, threshold 1/2", "selfreformer sod_t128"),
            ("SelfReformer + SAM, most confident mask", "selfreformer sam_conf"),
            ("SelfReformer + tuned vote", "selfreformer gc")]
    lines = [r"\begin{table}[t]",
             r"\caption{Agreement of two labs. On images that appear in two datasets, the mask of the other lab, the SOD maps, SAM's masks, and the vote are scored against the evaluation dataset's ground truth, on the images where the two labs' masks agree on the object (IoU $\geq .85$). The other labs are MSOD and MSRA-B for ECSSD, DUTS for HKU-IS, and MSRA-B and ECSSD for MSOD. The vote is not computed on MSOD, a tuning set. tIoU and BF as in Table~\ref{tab:outline}.}",
             r"\label{tab:twolab}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{@{}l" + "cc" * len(sets) + "@{}}", r"\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{s} ($n = {d[k]['n']}$)}}" for s, k in sets) + r" \\",
             "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(sets))),
             "Mask & " + " & ".join(["tIoU & BF"] * len(sets)) + r" \\", r"\midrule"]
    for label, key in rows:
        vals = []
        for _, k in sets:
            v = d[k].get(key)
            vals += [f3(v["tiou5"]), f3(v["bf"])] if v else ["--", "--"]
        lines.append(f"{label} & " + " & ".join(vals) + r" \\")
        if key in ("other lab", "samba gc"):
            lines.append(r"\midrule")
    lines += [r"\botrule", r"\end{tabular}", r"\end{table}"]
    (paper / "tables" / "twolab.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def far(paper):
    models = ["selfreformer", "samba", "mdsam", "vscode", "vstpp"]
    rob = {m: json.loads((RES / "error_robust" / f"{m}_all5.json").read_text()) for m in models}
    rep = {m: json.loads((RES / "review2" / f"report_{m}.json").read_text()) for m in NAMES}
    lines = [r"\begin{table}[t]",
             r"\caption{Where the error lies, by the distance $d$ to the ground-truth contour. Top: share (\%) of the wrong pixels of the SOD masks (threshold 1/2) with $d \leq 10$ pixels, as the range over five SOD models (SelfReformer, Samba, MDSAM, VSCode, VST++). Below, per SOD model: the share (\%) of the loss $1 - F$ of the SOD mask (at its $\Fmax$ threshold) in each band, and the share of that loss that an oracle recovers, which picks per image the best of the SOD mask and SAM's three masks.}",
             r"\label{tab:far}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}ll" + "c" * len(BENCH) + "@{}}", r"\toprule",
             " & & " + " & ".join(SHORT[b] for b in BENCH) + r" \\", r"\midrule"]
    near = []
    for b in BENCH:
        v = [100 * rob[m][b]["pixel"]["<=10px"]["pooled"] for m in models]
        near.append(f"{min(v):.0f}--{max(v):.0f}")
    lines.append(r"\multicolumn{2}{@{}l}{Wrong pixels with $d \leq 10$ (5 models)} & " + " & ".join(near) + r" \\")
    bands = (("$d \\leq 3$", [0]), ("$3 < d \\leq 10$", [1, 2]), ("$d > 10$", [3]))
    for m, name in NAMES.items():
        lines.append(r"\midrule")
        for i, (lab, sl) in enumerate(bands):
            loss = [100 * sum(rep[m][b]["oracle_band"]["loss_share"][j] for j in sl) for b in BENCH]
            first = f"\\multirow{{6}}{{*}}{{{name}}}" if i == 0 else ""
            lines.append(f"{first} & loss, {lab} & " + " & ".join(f"{x:.0f}" for x in loss) + r" \\")
        for lab, sl in bands:
            rec = []
            for b in BENCH:
                ob = rep[m][b]["oracle_band"]
                rec.append(100 * sum(ob["gain"][j] for j in sl) / max(sum(ob["loss"][j] for j in sl), 1e-12))
            lines.append(f" & oracle recovers, {lab} & " + " & ".join(f"{x:.0f}" for x in rec) + r" \\")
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
             r"\caption{Does the fusion head's better outline for Samba come from SAM? Trimap IoU (tIoU) and boundary F-measure (BF) as in Table~6 of the paper. Each head is binarized at the threshold that maximizes the measure on the tuning images (MSOD + MSRA-B1K). The heads are the first training runs.}",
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
    (paper / "tables" / "suppl_oracle_types.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def suppl_ambiguity(paper):
    d = json.loads((RES / "multi_answer" / "nulls.json").read_text())
    pm = {"samba": "Samba", "selfreformer": "SelfReformer", "mdsam": "MDSAM", "vscode": "VSCode", "vstpp": "VST++",
          "birefnet": "BiRefNet"}
    lines = [r"\begin{table*}[t]",
             r"\caption{Multi-annotator evidence against chance (Sect.~5.5 of the paper). Fixations: DUT-OMRON images of the part/whole type with the larger model mask, share (\%) whose added region holds a fixation, and the same region moved to random positions in the background. Agreement: PASCAL-S, mean share (\%) of the added pixels in segments chosen by at least 3 of 12 subjects, by error type, and at random positions. Multi-answer: PASCAL-S, share (\%) of the $\Fmax$ error explained at the quarter level and with any answer, with 95\% bootstrap intervals, and with every answer replaced by a random one that differs from the ground truth by the same area of segments. $n$: images.}",
             r"\label{tab:suppl_ambiguity}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{Fixations (DUT-OMRON)} & \multicolumn{3}{c}{Agreement (PASCAL-S)} & \multicolumn{2}{c}{Multi-answer (PASCAL-S)} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-8}",
             r"SOD model & real / chance & $n$ & whole & other object & boundary & $\geq \frac14$ & any \\", r"\midrule"]
    for m in ["samba", "selfreformer", "birefnet", "mdsam", "vscode", "vstpp"]:
        fx = d["omron_fixation"].get(m)
        ag = d["pascal_agreement"].get(m, {})
        ma = d["multi_answer_pascal"].get(m)
        cell = lambda v: f"{100 * v['real']:.0f} / {100 * v['null']:.0f} ({v['n']})" if v else "--"
        row = [pm[m], f"{100 * fx['real']:.0f} / {100 * fx['null']:.0f}" if fx else "--", str(fx["n"]) if fx else "--",
               cell(ag.get("whole_of_gt")), cell(ag.get("other_object")), cell(ag.get("boundary"))]
        for q in (">=0.25", "any"):
            if ma:
                v = ma[q]
                row.append(f"{100 * v['explained']:.0f} [{100 * v['ci'][0]:.0f}, {100 * v['ci'][1]:.0f}] / {100 * v['random_answers']:.0f}")
            else:
                row.append("--")
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\botrule", r"\end{tabular}", r"\end{table*}"]
    (paper / "tables" / "suppl_ambiguity.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def suppl_hr_outline(paper):
    d = json.loads((RES / "review2" / "hr_summary.json").read_text())
    pm = {"birefnet": "BiRefNet", "isnet": "IS-Net", "pgnet": "PGNet"}
    lines = [r"\begin{table*}[t]",
             r"\caption{The outline on the high-resolution test sets (Sect.~5.1 of the paper), at the 1024-pixel working resolution, against the ground truth resized to it. Trimap IoU (tIoU) and boundary F-measure (BF) of the SOD map at one half and at its $\Fmax$ threshold, and of SAM's most confident mask (zoom-in prompt). Right: share (\%) of the SOD mask's loss within 3 pixels of the contour, and the share of that loss that the one-candidate oracle recovers.}",
             r"\label{tab:suppl_hr_outline}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}llcccccccc@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{SOD, 1/2} & \multicolumn{2}{c}{SOD, $\Fmax$ thr.} & \multicolumn{2}{c}{SAM} & \multicolumn{2}{c}{$d \leq 3$} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
             r"SOD model & Test set & tIoU & BF & tIoU & BF & tIoU & BF & loss & oracle rec. \\", r"\midrule"]
    prev = None
    for k, v in d.items():
        m, ds = k.split(" ")
        if prev and prev != m:
            lines.append(r"\midrule")
        prev = m
        lines.append(f"{pm[m]} & {ds.replace('-1k', '')} & " + " & ".join(
            [f3(v['sod5'][0]), f3(v['sod5'][1]), f3(v['sodF'][0]), f3(v['sodF'][1]), f3(v['sam'][0]), f3(v['sam'][1]),
             f"{100 * v['loss'][0]:.0f}", f"{100 * v['rec'][0]:.0f}"]) + r" \\")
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
    print("wrote outline.tex, twolab.tex, far.tex, suppl_head_outline.tex, suppl_oracle_types.tex, suppl_ambiguity.tex")


if __name__ == "__main__":
    main()
