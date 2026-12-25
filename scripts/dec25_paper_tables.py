"""Dec 25: supplement tables for the draft7 revision, written from the result jsons.
  suppl_dose.tex        the vote's gain over the degraded Samba map per dose and kind of error (results/dec24_dose/dose_table.json,
                        written by scripts/fig_dose.py), with Samba's own maps and SelfReformer
  suppl_promptsel.tex   the prompt chosen on the tuning images (results/dec24_prompt_select/prompt_select.json)

  python -I scripts/dec25_paper_tables.py --out <paper>/tables
"""
import argparse
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
HEAD = "Dose & DUTS-TE & ECSSD & OMRON & PASCAL & HKU-IS \\\\"


def g(x, d=3):
    s = f"{x:+.{d}f}".replace("+0.", "+.").replace("-0.", "$-$.")
    return s


def dose(out):
    t = json.loads((R / "dec24_dose" / "dose_table.json").read_text())
    ev = json.loads((R / "dec24_dose" / "eval_samba_mor_f100.json").read_text())["datasets"]
    rows = []
    rows.append("Samba's maps (0) & " + " & ".join(g(ev[b]["samba"]["gain"]) for b in BENCH) + " \\\\")
    rows.append("SelfReformer & " + " & ".join(g(ev[b]["selfreformer"]["gain"]) for b in BENCH) + " \\\\")
    for src, name in (("obj", "SAM's automatic masks"), ("col", "color regions"), ("mor", "blur, dilate, erode")):
        rows.append("\\midrule")
        rows.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{Errors from {name}}}}} \\\\")
        for f in ("0.5", "1.0", "1.5", "2.0", "2.5"):
            if f not in t[BENCH[0]][src]:
                continue
            cells = [f"{g(t[b][src][f][1])} ({t[b][src][f][2] * 100:.0f}\\%)" for b in BENCH]
            rows.append(f"\\quad {float(f):g} & " + " & ".join(cells) + " \\\\")
    tex = ("\\begin{table*}[t]\n\\caption{The vote's gain in $\\Fmax$ over Samba's maps degraded by three kinds of error, at doses of 0.5 to 2.5 "
           "times the gap from Samba's $\\Fmax$ to SelfReformer's on each dataset (dose 1 is SelfReformer's $\\Fmax$), with the vote retuned "
           "on each set of degraded maps by the paper's search, and in parentheses its share of the per-image oracle's gain. The first two "
           "rows give the vote's gain for Samba's own maps and for SelfReformer. The outline errors were run up to dose 2. Gains are "
           "computed before rounding.}\n\\label{tab:suppl_dose}\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
           "\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n" + HEAD + "\n\\midrule\n"
           + "\n".join(rows) + "\n\\botrule\n\\end{tabular}\\end{adjustbox}\n\\end{table*}\n")
    (out / "suppl_dose.tex").write_text(tex, encoding="utf-8")


def promptsel(out):
    p = json.loads((R / "dec24_prompt_select" / "prompt_select.json").read_text())
    names = {"plain": "plain", "zoom": "zoom-in (ours)", "zoom+box": "zoom-in, box", "logit+box": "box prompt"}
    rows = []
    for m, mn in (("samba", "Samba"), ("selfreformer", "SelfReformer")):
        r = p[m]
        rows.append(f"\\midrule\n\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{mn}}}}} \\\\")
        for probe, key in (("vote", "tune_F"), ("head", "val_F")):
            for k, v in r[probe].items():
                lab = f"{probe}, {names[k]}"
                if k == r[probe + "_choice"]:
                    lab = f"\\textbf{{{lab}}}"
                bench = " & ".join(f"{v['bench'][b]:.3f}"[1:] for b in BENCH) if "bench" in v else " & & & &"
                rows.append(f"{lab} & {v[key]:.4f}"[:-6] + f"{v[key]:.4f}"[1:] + " & " + bench + " \\\\")
    tex = ("\\begin{table*}[t]\n\\caption{The prompt chosen on the tuning images. For the vote, the tuning $\\Fmax$ of the paper's search on "
           "all 5167 tuning images, for the head the best validation $F$ on MSOD and MSRA-B1K (mean over its runs), and for the head its "
           "benchmark $\\Fmax$ (mean over its runs). The choice is in bold. The votes' benchmark results are in "
           "Table~\\ref{tab:variants}. Nothing here uses the benchmarks to choose.}\n\\label{tab:suppl_promptsel}\n\\centering\n\\footnotesize\n"
           "\\setlength{\\tabcolsep}{3pt}\n\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n"
           "Probe and prompt & Tuning & DUTS-TE & ECSSD & OMRON & PASCAL & HKU-IS \\\\\n" + "\n".join(rows)
           + "\n\\botrule\n\\end{tabular}\\end{adjustbox}\n\\end{table*}\n")
    (out / "suppl_promptsel.tex").write_text(tex, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    dose(out)
    promptsel(out)
    print("wrote", out / "suppl_dose.tex", out / "suppl_promptsel.tex")


if __name__ == "__main__":
    main()
