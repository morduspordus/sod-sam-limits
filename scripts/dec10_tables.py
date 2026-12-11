"""Supplement tables of the Dec 10 reviews (dec10_* reviews).

  sameobj   results/dec10/outline_sameobj.json (outline_sameobj.py)  -> tables/suppl_outline_sameobj.tex
  scaled    results/dec10/<m>_scaled.json (error_scaled.py)         -> tables/suppl_err_scaled.tex
  summary   prints the ranges quoted in the text (no file)

  python scripts/dec10_tables.py --paper <paper dir> [--only sameobj scaled summary]
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D10 = ROOT / "results" / "dec10"
DS = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
SHORT = {"DUT-OMRON": "OMRON", "PASCAL-S": "PASCAL"}
MODELS = ["samba", "selfreformer", "mdsam", "vscode", "vstpp"]
NAMES = {"samba": "Samba", "selfreformer": "SelfReformer", "mdsam": "MDSAM", "vscode": "VSCode", "vstpp": "VST++"}


def load(p):
    return json.loads(Path(p).read_text())


def sg(x):
    s = f"{x:+.3f}".replace("0.", ".")
    return "$-$" + s[1:] if s.startswith("-") else s


def cell(v):
    star = "$^{*}$" if v["ci"][0] > 0 or v["ci"][1] < 0 else ""
    return sg(v["diff"]) + star


def table(label, cap, head, rows, colspec, star=True):
    env = "table*" if star else "table"
    out = [f"\\begin{{{env}}}[t]", f"\\caption{{{cap}}}", f"\\label{{{label}}}", "\\centering", "\\footnotesize",
           "\\setlength{\\tabcolsep}{3pt}", "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%",
           f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    for r in rows:
        out.append(r if isinstance(r, str) else " & ".join(r) + " \\\\")
    out += ["\\botrule", "\\end{tabular}", "}", f"\\end{{{env}}}", ""]
    return "\n".join(out)


SUBS = [("all", "all images"), ("gt>=0.80", "both IoU $\\geq .80$"), ("gt>=0.90", "both IoU $\\geq .90$"),
        ("gt>=0.95", "both IoU $\\geq .95$"), ("pair>=0.90", "masks agree, IoU $\\geq .90$")]
MEAS = [("BF@1", "BF@1"), ("BF@3", "BF@3"), ("BF@8", "BF@8"), ("tIoU@2", "tIoU@2"), ("tIoU@5", "tIoU@5"),
        ("BIoU@3", "BIoU@3")]


def sameobj_table(paper):
    r = load(D10 / "outline_sameobj.json")
    rows = []
    for m in ("samba", "selfreformer"):
        rows.append(f"\\multicolumn{{{2 + len(MEAS)}}}{{@{{}}l}}{{\\emph{{{NAMES[m]}}}}} \\\\")
        for d in DS:
            for i, (key, name) in enumerate(SUBS):
                b = r[m][d][key]
                lead = SHORT.get(d, d) if i == 0 else ""
                rows.append([lead, f"{name} ({b['n']}, {round(100 * b['share'])}\\%)"] + [cell(b[k]) for k, _ in MEAS])
            if d != DS[-1]:
                rows.append("\\addlinespace[2pt]")
    cap = (r"The outline comparison of Table~\ref{tab:suppl_outline_robust} on images where both masks segment the same "
           r"object. Difference SAM $-$ SOD map (SAM's mean probability map and the SOD map, both binarized at the "
           r"thresholds of Table~\ref{m-tab:outline} of the paper chosen on the tuning images, zoom-in prompt) in the boundary F-measure "
           r"with a tolerance of 1, 3 and 8 pixels, the trimap IoU within 2 and 5 pixels, and the Boundary IoU "
           r"(3 pixels). ``Both IoU $\geq t$'': images on which both binarized masks have a region IoU of at least $t$ "
           r"with the ground truth, so both segment the annotated object. ``Masks agree'': images on which the two "
           r"masks have an IoU of at least .90 with each other, whatever the ground truth. In parentheses: the number "
           r"and share of the images. ``All images'' reproduces Table~\ref{tab:suppl_outline_robust}. $^{*}$: the paired "
           r"95\% bootstrap interval over images excludes zero.")
    head = ["", "Images"] + [n for _, n in MEAS]
    (paper / "tables" / "suppl_outline_sameobj.tex").write_text(
        table("tab:suppl_outline_sameobj", cap, head, rows, "@{}ll" + "c" * len(MEAS) + "@{}"), encoding="utf-8")
    print("wrote suppl_outline_sameobj.tex")


CUTS = [("abs10", "10 px"), ("obj0.1", r"$0.1\,r_G$"), ("obj0.2", r"$0.2\,r_G$"), ("img0.025", r"2.5\% of side")]
TYPES = ["boundary", "part/whole", "extent", "other object", "mixed"]


def rng(vals):
    lo, hi = round(100 * min(vals)), round(100 * max(vals))
    return f"{lo}" if lo == hi else f"{lo}--{hi}"


def scaled_table(paper):
    r = {m: load(D10 / f"{m}_scaled.json") for m in MODELS}
    rows = [f"\\multicolumn{{{1 + len(DS)}}}{{@{{}}l}}{{\\emph{{Share (\\%) of the wrong pixels / of the loss "
            f"farther from the contour than}}}} \\\\"]
    for key, name in CUTS:
        rows.append([name] + [rng([r[m][d]["far"][key]["pixels"] for m in MODELS]) + " / "
                              + rng([r[m][d]["far"][key]["loss"] for m in MODELS]) for d in DS])
    rows.append("\\midrule")
    rows.append(f"\\multicolumn{{{1 + len(DS)}}}{{@{{}}l}}{{\\emph{{Share (\\%) of the loss by error type (Table~\\ref{{m-tab:errors}} of "
                f"the paper)}}}} \\\\")
    for t in TYPES:
        rows.append([t] + [rng([r[m][d]["types_loss"][t] for m in MODELS]) for d in DS])
    cap = (r"Where the error lies, with one binarization. Each SOD map is binarized once per benchmark, at the "
           r"threshold of its $\Fmax$, and the loss $1 - F$, the wrong pixels, and the error type all use that mask "
           r"(Table~\ref{tab:far} and Table~\ref{m-tab:errors} of the paper threshold the map at one half, or at 127/255 of its maximum, "
           r"for the pixel shares and the types). Ranges over the five SOD models of Table~\ref{tab:far} (our maps of "
           r"MDSAM, VSCode, and VST++). Distances are to the ground-truth contour, with the cutoff fixed (10 pixels, "
           r"the paper's), scaled to the object ($r_G$ is the radius of a disk with the area of the ground truth), or "
           r"scaled to the image (its longer side). The loss of an image is split in proportion to its wrong pixels. "
           r"The error types use the thresholds of Table~\ref{m-tab:errors} of the paper.")
    head = [""] + [SHORT.get(d, d) for d in DS]
    (paper / "tables" / "suppl_err_scaled.tex").write_text(
        table("tab:suppl_err_scaled", cap, head, rows, "@{}l" + "c" * len(DS) + "@{}"), encoding="utf-8")
    print("wrote suppl_err_scaled.tex")


def summary():
    r = {m: load(D10 / f"{m}_scaled.json") for m in MODELS}
    far = [r[m][d]["far"]["abs10"]["pixels"] for m in MODELS for d in DS]
    print(f"wrong pixels beyond 10 px, all models and benchmarks: {min(far):.1%} to {max(far):.1%}")
    for d in DS:
        w = [1 - r[m][d]["far"]["abs10"]["pixels"] for m in MODELS]
        print(f"  {d:9s} within 10 px {min(w):.1%} to {max(w):.1%}")
    dif = {k: max(abs(r[m][d]["far"][k]["pixels"] - r[m][d]["far"]["abs10"]["pixels"]) for m in MODELS for d in DS)
           for k in ("obj0.1", "img0.025")}
    print("max change of the pixel share against 10 px:", {k: f"{v:.1%}" for k, v in dif.items()})
    for d in DS:
        b = [r[m][d]["types_loss"]["boundary"] for m in MODELS]
        print(f"  {d:9s} boundary type {min(b):.1%} to {max(b):.1%}")
    s = load(D10 / "outline_sameobj.json")
    for m in ("samba", "selfreformer"):
        for key in ("gt>=0.90", "gt>=0.95", "pair>=0.90"):
            print(m, key, " ".join(f"{d[:5]} n={s[m][d][key]['n']} BF@3 {s[m][d][key]['BF@3']['diff']:+.3f} "
                                   f"BF@8 {s[m][d][key]['BF@8']['diff']:+.3f} tIoU@5 {s[m][d][key]['tIoU@5']['diff']:+.3f}"
                                   for d in DS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True)
    ap.add_argument("--only", nargs="+", default=["sameobj", "scaled", "summary"])
    args = ap.parse_args()
    paper = Path(args.paper)
    if "sameobj" in args.only:
        sameobj_table(paper)
    if "scaled" in args.only:
        scaled_table(paper)
    if "summary" in args.only:
        summary()


if __name__ == "__main__":
    main()
