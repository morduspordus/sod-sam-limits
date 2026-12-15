"""Dec 15 (CVIU reviews): error type x distance to the contour, for Samba (and SelfReformer), from the review2 records.

Per image of a benchmark: the error type of the SOD mask (review2 'cat', error_types.classify at 127/255, as Table
errors) and its loss 1 - F at the dataset's F^max threshold split by the distance d to the ground-truth contour
(review2 oracle 'loss_band': d <= 3, (3, 5], (5, 10], > 10 px, as Table far). Summed over the images, each cell is the
share of the benchmark's total loss. Check: the band totals must reproduce Table far (the loss shares by distance).

  python -I scripts/dec15_type_distance.py [--table <path> ...]
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

R2 = Path(__file__).resolve().parents[1] / "results" / "review2"
OUT = Path(__file__).resolve().parents[1] / "results" / "dec15"
BENCH = ("DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS")


def load(model, ds):
    recs = pickle.load(open(R2 / f"{model}_{ds}.pkl", "rb"))["records"]
    return [r for r in recs if not r["gt_empty"]]


def crosstab(model, ds):
    recs = load(model, ds)
    cats = sorted({r["cat"] for r in recs})
    M = {c: np.zeros(4) for c in cats}
    for r in recs:
        M[r["cat"]] += np.array(r["oracle"]["loss_band"], float)
    tot = sum(v.sum() for v in M.values())
    return {c: (M[c] / tot).tolist() for c in cats}, len(recs)


def main():
    res = {}
    for model in ("samba", "selfreformer"):
        res[model] = {}
        for ds in BENCH:
            ct, n = crosstab(model, ds)
            bands = np.sum([np.array(v) for v in ct.values()], axis=0)
            res[model][ds] = {"n": n, "cells": ct, "bands": bands.tolist()}
            far = {c: v[3] for c, v in ct.items()}
            print(f"{model:12s} {ds:9s} bands <=3 {bands[0]:.2f} 3-10 {bands[1] + bands[2]:.2f} >10 {bands[3]:.2f} | far loss by type: "
                  + " ".join(f"{c} {100 * far[c]:.0f}" for c in ct), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "type_distance.json").write_text(json.dumps(res, indent=1))
    args = sys.argv[1:]
    if args[:1] == ["--table"]:
        for p in args[1:]:
            table(res, Path(p))


# the paper's five types (Table errors) from the finer stored ones
NAMES = [(("boundary",), "boundary"), (("part_of_gt", "whole_of_gt"), "part/whole"),
         (("over_extent", "under_extent"), "extent"), (("other_object",), "other object"), (("mixed",), "mixed")]


def table(res, path):
    L = [r"\begin{table*}[t]",
         r"\caption{Error type against distance to the contour (Sect.~\ref{m-sec:errors} of the paper). For Samba, the "
         r"share (\%) of each benchmark's total loss $1 - F$ (each SOD mask at the benchmark's $\Fmax$ threshold, as in "
         r"Table~\ref{m-tab:far} of the paper) by the error type of the image (as in Table~\ref{m-tab:errors} of the paper, "
         r"mask at 127/255) and by the distance $d$ of the wrong pixels to the ground-truth contour. Each benchmark's "
         r"cells sum to 100. The last row of each block is the band total of Table~\ref{m-tab:far} of the paper.}",
         r"\label{tab:suppl_type_distance}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}l" + "ccc" * 5 + r"@{}}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{d}}}" for d in ("DUTS-TE", "ECSSD", "OMRON", "PASCAL", "HKU-IS")) + r" \\",
         "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(5)),
         "Type & " + " & ".join([r"$\leq 3$", r"3--10", r"$> 10$"] * 5) + r" \\", r"\midrule"]
    m = res["samba"]
    for key, label in NAMES:
        cells = []
        for ds in BENCH:
            v = np.sum([np.array(m[ds]["cells"].get(k, [0, 0, 0, 0])) for k in key], axis=0)
            cells += [f"{100 * v[0]:.0f}", f"{100 * (v[1] + v[2]):.0f}", f"{100 * v[3]:.0f}"]
        L.append(label + " & " + " & ".join(cells) + r" \\")
    stored = {k for ds in BENCH for k in m[ds]["cells"]}
    assert stored == {k for key, _ in NAMES for k in key}, stored     # every stored type is in one of the five
    L.append(r"\midrule")
    cells = []
    for ds in BENCH:
        b = m[ds]["bands"]
        cells += [f"{100 * b[0]:.0f}", f"{100 * (b[1] + b[2]):.0f}", f"{100 * b[3]:.0f}"]
    L.append("all types & " + " & ".join(cells) + r" \\")
    L += [r"\botrule", r"\end{tabular}", r"\end{table*}", ""]
    path.write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
