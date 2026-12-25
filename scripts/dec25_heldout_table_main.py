"""Dec 25 (reviews dec25b r1, r4): the main-text table of the confirmatory held-out family. Each rung minus Samba's vote on
HRSOD-TE-1k, UHRSD-TE-1k and THUR15K, under F^max and with every soft map at its threshold from the validation images
(results/dec24_heldout_holm/heldout_holm[_ftune][_b10000].json), * where significant after Holm's correction over the
family's 21 tests; first row the vote minus the Samba map at validation thresholds.

  python -I scripts/dec25_heldout_table_main.py --out <paper>/tables/heldout_main.tex [--b10000]
"""
import argparse
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results" / "dec24_heldout_holm"
SETS = ["HRSOD-TE-1k", "UHRSD-TE-1k", "THUR15K"]
ROWS = [("head", "our fusion head (first run)"), ("conf_p2", "SAM's mask, box prompt"),
        ("oof", "DUTS-TR head"), ("oofemb", "\\quad with SAM's embedding"), ("colreg", "\\quad with color regions"),
        ("dec", "DUTS-TR decoder"), ("lora", "\\quad with LoRA")]


def fmt(v, sig):
    s = ".000" if abs(v) < 0.0005 else f"{v:+.3f}".replace("+0.", "+.").replace("-0.", "$-$.")
    return s + ("$^{*}$" if sig else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--b10000", action="store_true")
    a = ap.parse_args()
    suf = "_b10000" if a.b10000 else ""
    fm = json.loads((R / f"heldout_holm{suf}.json").read_text())["datasets"]
    ft = json.loads((R / f"heldout_holm_ftune{suf}.json").read_text())["datasets"]
    lines = ["vote $-$ Samba map & " + " & ".join(
        f"& {fmt(ft[d]['vote-sod']['mean'], ft[d]['vote-sod']['ci'][0] > 0 or ft[d]['vote-sod']['ci'][1] < 0)}" for d in SETS) + " \\\\",
        "\\midrule", "\\multicolumn{7}{@{}l}{\\emph{rung $-$ vote}} \\\\"]
    for k, name in ROWS:
        cells = []
        for d in SETS:
            x, y = fm[d][f"{k}-vote"], ft[d][f"{k}-vote"]
            cells.append(f"{fmt(x['mean'], x['holm_sig'])} & {fmt(y['mean'], y['holm_sig'])}")
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    b = "10000" if a.b10000 else "2000"
    tex = ("\\begin{table}[t]\n\\caption{The confirmatory family on three held-out benchmarks for Samba, each rung's $F$ minus "
           "that of the vote, under $\\Fmax$ (each soft map at its best threshold on the test images) and with each soft map "
           "binarized at its threshold from the validation images MSOD and MSRA-B1K (``val.''). $^{*}$ significant after "
           f"Holm's correction over the 21 tests of each measure (paired bootstrap over images, {b} resamples, nested over "
           "the three runs of the DUTS-TR rungs). The first row gives the vote's own gain over the Samba map at validation "
           "thresholds ($^{*}$, 95\\% interval excludes zero). Sect.~\\ref{sec:suppl_heldout} gives the gains over the Samba "
           "map and the fixed threshold one half.}\n\\label{tab:heldout}\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
           "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n & \\multicolumn{2}{c}{HRSOD-TE} & \\multicolumn{2}{c}{UHRSD-TE} & "
           "\\multicolumn{2}{c}{THUR15K} \\\\\n & $\\Fmax$ & val. & $\\Fmax$ & val. & $\\Fmax$ & val. \\\\\n\\midrule\n"
           + "\n".join(lines) + "\n\\botrule\n\\end{tabular}\n\\end{table}\n")
    Path(a.out).write_text(tex, encoding="utf-8")
    print(tex)


if __name__ == "__main__":
    main()
