"""Dec 18: LaTeX table of the box-prompt experiment (Table S-boxprompt of version D) and the summary numbers quoted
in the text, from results/dec18_boxprompt/eval_<sod>.json, eval_<sod>_p0.json and outline.json.

  python -I scripts/dec18_box_table.py <out.tex>
"""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results" / "dec18_boxprompt"
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
SODS = [("samba", "Samba"), ("selfreformer", "SelfReformer")]


def num(x, nd=3):
    s = f"{x:+.{nd}f}".replace("0.", ".", 1)
    return s.replace("-", "$-$")


def cell(d):
    sig = d["ci"][0] > 0 or d["ci"][1] < 0
    return num(d["diff"] if "diff" in d else d["mean"]) + ("$^{*}$" if sig else "")


def main(out):
    ev = {s: json.load(open(R / f"eval_{s}.json"))["datasets"] for s, _ in SODS}
    p0 = {s: json.load(open(R / f"eval_{s}_p0.json"))["datasets"] for s, _ in SODS}
    ol = json.load(open(R / "outline.json"))["tags"]
    cols = BENCH + ["SOC-Val"]
    rows_f = [("Vote, paper's prompt $-$ SOD map", "vote_paper-sod"),
              ("Vote, P1 $-$ vote, paper's prompt", "vote_P1-vote_paper"),
              ("Vote, P2 $-$ vote, paper's prompt", "vote_P2-vote_paper"),
              ("SAM mask, paper's prompt $-$ SOD map", "conf_paper-sod"),
              ("SAM mask, P1 $-$ SOD map", "conf_P1-sod"),
              ("SAM mask, P2 $-$ SOD map", "conf_P2-sod"),
              ("SAM mask, P2 $-$ SAM mask, paper's prompt", "conf_P2-conf_paper")]
    L = []
    L += [r"\begin{table*}[t]",
          r"\caption{The box of the thresholded SOD map added to the zoom-in prompt. P1 adds it to the paper's encoding of the map ($0, \dots, 255$ as logits), and P2 to twice the logit of the max-normalized map clipped to $[0.01, 0.99]$ (Sect.~\ref{sec:suppl_variants}). The box encloses the pixels at or above half of the map's maximum. For each prompt the vote is retuned by the paper's search on all 5167 tuning images, and the SAM mask is its most confident mask. (a) Paired differences of $\Fmax$. (b) Paired differences of the outline against the SOD map, as in Table~\ref{tab:suppl_outline_ci}, for SAM's most confident mask (conf.) and SAM's mean probability map (mean). The mean map and the SOD map are binarized at the threshold that maximizes the measure on the tuning images. $^{*}$, the 95\% bootstrap interval over images (2000 resamples) excludes zero.}",
          r"\label{tab:suppl_boxprompt}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
          r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
          r"\multicolumn{8}{@{}l}{(a) $\Fmax$} \\",
          r"SOD model & Difference & DUTS-TE & ECSSD & DUT-OMRON & PASCAL-S & HKU-IS & SOC \\", r"\midrule"]
    for s, name in SODS:
        for i, (lab, k) in enumerate(rows_f):
            first = rf"\multirow{{{len(rows_f)}}}{{*}}{{{name}}}" if i == 0 else ""
            L.append(f"{first} & {lab} & " + " & ".join(cell(ev[s][c][k]) for c in cols) + r" \\")
        L.append(r"\midrule")
    L.pop()
    L += [r"\midrule", r"\multicolumn{8}{@{}l}{(b) Outline, tIoU / BF} \\",
          r"SOD model & Map, prompt & DUTS-TE & ECSSD & DUT-OMRON & PASCAL-S & HKU-IS & \\", r"\midrule"]
    tags = [("p", "paper's prompt"), ("box", "P1"), ("logit_box", "P2")]
    for s, name in SODS:
        n = 0
        for m, mlab in (("conf", "conf."), ("pmean", "mean")):
            for t, tl in tags:
                first = rf"\multirow{{6}}{{*}}{{{name}}}" if n == 0 else ""
                n += 1
                key = "conf-sod_tuned" if m == "conf" else "pmean_tuned-sod_tuned"
                cs = []
                for b in BENCH:
                    r = ol[t][s][b]
                    cs.append(cell(r["tiou5"][key]) + " / " + cell(r["bf"][key]))
                L.append(f"{first} & {mlab}, {tl} & " + " & ".join(cs) + r" & \\")
        L.append(r"\midrule")
    L.pop()
    L += [r"\botrule", r"\end{tabular}", "}", r"\end{table*}", ""]
    Path(out).write_text("\n".join(L), encoding="utf-8", newline="\n")

    # summary numbers for the text
    def rng(vals):
        return f"{min(vals):+.4f} .. {max(vals):+.4f}"
    for s, _ in SODS:
        print(s)
        for k in ["vote_P1-vote_paper", "vote_P2-vote_paper", "conf_P2-conf_paper", "conf_P2-sod", "conf_P1-conf_paper"]:
            print(f"  {k:22s} bench {rng([ev[s][c][k]['diff'] for c in BENCH])}  +SOC {rng([ev[s][c][k]['diff'] for c in cols])}")
        print("  P0 vote - vote_paper", rng([p0[s][c]["vote_P0-vote_paper"]["diff"] for c in cols]),
              " conf", rng([p0[s][c]["conf_P0-conf_paper"]["diff"] for c in cols]))
        print("  P2 pmean row:", " ".join(f"{ol['logit_box'][s][b]['tiou5']['pmean_tuned-sod_tuned']['mean']:+.3f}/"
                                         f"{ol['logit_box'][s][b]['bf']['pmean_tuned-sod_tuned']['mean']:+.3f}" for b in BENCH))


if __name__ == "__main__":
    main(sys.argv[1])
