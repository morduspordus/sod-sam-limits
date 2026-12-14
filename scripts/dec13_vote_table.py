"""Dec 13 reviews (TPAMI W2, IJCV minor 6): table of the decoded-vote statistics and the near-contour shares by error
type, per benchmark, from results/review2/dec12b_stats.json (scripts/dec12b_stats.py), Samba.

  python -I scripts/dec13_vote_table.py --paper <paper dir>
"""
import argparse
import json
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results" / "review2" / "dec12b_stats.json"
BENCH = [("DUTS-TE", "DUTS-TE"), ("ECSSD", "ECSSD"), ("DUT-OMRON", "OMRON"), ("PASCAL-S", "PASCAL"), ("HKU-IS", "HKU-IS")]


def pct(x):
    return f"{100 * x:.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True)
    args = ap.parse_args()
    d = json.loads(RES.read_text())
    rows = [
        ("Mask removed by the vote (\\%)", lambda b: pct(d[b]["vote"]["rem_5_mask"])),
        ("Vote outside the mask ($10^{-7}$ of mask area)", lambda b: f"{1e7 * d[b]['vote']['add_5_mask']:.1f}"),
        ("Mask pixels at 254/255 (\\%)", lambda b: pct(d[b]["clip_share"])),
        ("\\emph{Wrong pixels within 5 px of the contour (\\%)}", None),
        ("\\quad boundary", lambda b: pct(d[b]["near_by_type"]["boundary"]["near5"])),
        ("\\quad over-extent", lambda b: pct(d[b]["near_by_type"]["over_extent"]["near5"])),
        ("\\quad under-extent", lambda b: pct(d[b]["near_by_type"]["under_extent"]["near5"])),
        ("\\quad all images", lambda b: pct(d[b]["near_all"]["near5"])),
        ("Images: boundary/over/under",
         lambda b: "/".join(str(d[b]["near_by_type"][t]["n"]) for t in ("boundary", "over_extent", "under_extent"))),
    ]
    lines = [
        "\\begin{table*}[t]",
        "\\caption{The decoded vote and the extent errors of Samba, per benchmark (Sects.~\\ref{m-sec:gain} and~\\ref{m-sec:errors} "
        "of the paper). Top: the share of the Samba mask (its map at one half) that the tuned vote removes, the area of the "
        "vote outside that mask as a fraction of the mask's area, and the share of the mask's pixels at the clipping limit "
        "of the 8-bit map. Bottom: the share of the wrong pixels of the Samba mask at its $\\Fmax$ threshold that lie within "
        "5 pixels of the ground-truth contour, on the images of each error type (types as in Table~\\ref{m-tab:errors} of the "
        "paper, from the map at 127/255 of its maximum).}",
        "\\label{tab:suppl_vote_stats}",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{@{}lccccc@{}}",
        "\\toprule",
        " & " + " & ".join(s for _, s in BENCH) + " \\\\",
        "\\midrule",
    ]
    for lab, f in rows:
        if f is None:
            lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{{lab}}} \\\\")
        else:
            lines.append(lab + " & " + " & ".join(f(b) for b, _ in BENCH) + " \\\\")
    lines += ["\\botrule", "\\end{tabular}", "\\end{table*}", ""]
    out = Path(args.paper) / "tables" / "suppl_vote_stats.tex"
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
