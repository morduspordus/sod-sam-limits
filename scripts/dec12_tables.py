"""Supplement tables for the Dec 11 reviews, from dec12_outline.py's reports (results/review2/dec12_outline_*.json).

  suppl_outline_enc.tex   Samba: SAM's mean probability map minus the SOD map (both tuned) under the three prompt
                          encodings, the union rule and the most confident mask minus the SOD map at 1/2;
                          tIoU, BF, BF precision, BF recall, with 95% paired bootstrap intervals
  suppl_dec_outline.tex   Samba: fine-tuned decoders (MSRA-B4K with the released maps, MSRA-B4K with the
                          half-DUTS-TR models' maps, DUTS-TR out-of-fold, its 3950-image subset) at 1/2 minus the SOD
                          map at 1/2: mean over the three runs and the range of the runs

  python -I scripts/dec12_tables.py --out <paper>/tables
"""
import argparse
import json
from pathlib import Path

R2 = Path(__file__).resolve().parents[1] / "results" / "review2"
BENCH = ("DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS")
MEAS = (("tiou5", "tIoU"), ("bf", "BF"), ("bf_p", "BF-P"), ("bf_r", "BF-R"))


def num(x):
    s = f"{x:+.3f}"
    if s in ("+0.000", "-0.000"):
        return ".000"
    return s.replace("0.", ".").replace("-", "$-$")


def bound(x):
    """An interval bound; four decimals where three would print .000 (as Table S-bootstrap)."""
    s = f"{x:+.3f}"
    if s in ("+0.000", "-0.000"):
        s = f"{x:+.4f}"
    return s.replace("0.", ".", 1).replace("-", "$-$")


def cell(c):
    return f"{num(c['mean'])} [{bound(c['ci'][0])}, {bound(c['ci'][1])}]" + ("$^{*}$" if sig(c) else "")


def sig(c):
    return c["ci"][0] > 0 or c["ci"][1] < 0


def enc_table(p, cl):
    cols = [("(a)", lambda ds, m: p["p"]["samba"][ds]["enc"][m]["pmean_tuned-sod_tuned"]),
            ("(b)", lambda ds, m: cl["binary"]["samba"][ds]["enc"][m]["pmean_tuned-sod_tuned"]),
            ("(c)", lambda ds, m: cl["logit"]["samba"][ds]["enc"][m]["pmean_tuned-sod_tuned"]),
            ("(d)", lambda ds, m: p["p"]["samba"][ds]["rule"][m]),
            ("(e)", lambda ds, m: p["p"]["samba"][ds]["enc"][m]["conf-sod_t128"])]
    L = [r"\begin{table*}[t]",
         r"\caption{SAM's outline for Samba under other encodings of the mask prompt, the union rule, and the boundary "
         r"F-measure split into precision and recall. Paired differences with 95\% bootstrap intervals over images "
         r"(2000 resamples). (a) to (c) SAM's mean probability map minus the Samba map, both at the threshold that "
         r"maximizes the measure on the tuning images (BF-P and BF-R at the BF threshold), with the paper's prompt "
         r"(the saliency map as logits $0, \dots, 255$), the map binarized at one half as $\pm 10$ logits, and twice "
         r"the logit of the map (Binary and Logit of Table~\ref{tab:suppl_prompt}). (d) The rule ``Samba mask or at least two of SAM's three masks'' minus "
         r"the Samba mask, both at one half (paper's prompt). (e) SAM's most confident mask minus the Samba mask at "
         r"one half (paper's prompt). tIoU: trimap IoU within 5 pixels. BF: boundary F-measure with a 3-pixel "
         r"tolerance, BF-P and BF-R its precision and recall. $^{*}$: the interval excludes zero. Bounds that would "
         r"round to .000 are given with four decimals.}",
         r"\label{tab:suppl_outline_enc}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
         r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
         r" & & \multicolumn{3}{c}{SAM's mean probability map, tuned} & \multicolumn{2}{c}{At one half} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
         r"Benchmark & Measure & (a) paper's prompt & (b) $\pm 10$ & (c) $2 L(s)$ & (d) union rule & (e) most confident \\",
         r"\midrule"]
    for i, ds in enumerate(BENCH):
        for j, (m, name) in enumerate(MEAS):
            first = rf"\multirow{{4}}{{*}}{{{ds}}}" if j == 0 else ""
            L.append(f"{first} & {name} & " + " & ".join(cell(f(ds, m)) for _, f in cols) + r" \\")
        if i < len(BENCH) - 1:
            L.append(r"\midrule")
    L += [r"\botrule", r"\end{tabular}", r"}", r"\end{table*}"]
    return "\n".join(L) + "\n"


def dec_table(cl, half):
    groups = [("MSRA-B4K, released Samba's maps", cl["p_dec"]["samba"], "dec_b4k"),
              ("MSRA-B4K, maps of the half-DUTS-TR models", half["p_half"]["samba"], "dec_half"),
              ("DUTS-TR, out-of-fold maps", cl["p_dec"]["samba"], "dec_oof"),
              ("3950 DUTS-TR images, out-of-fold maps", cl["p_dec"]["samba"], "dec_sub")]
    L = [r"\begin{table*}[t]",
         r"\caption{Outline of SAM~2.1 with a fine-tuned mask decoder for Samba, by training data: the decoder's map "
         r"at one half minus the Samba map at one half. Mean over the three training runs, with the range of the runs "
         r"in parentheses. The second row trains on MSRA-B4K with the maps of the two Samba models trained on halves "
         r"of DUTS-TR (Table~\ref{tab:suppl_oof}), each on the images of MSRA-B4K that it computes (half of them each). "
         r"tIoU: trimap IoU within 5 pixels. BF: boundary F-measure with a 3-pixel tolerance, BF-P and BF-R its "
         r"precision and recall.}",
         r"\label{tab:suppl_dec_outline}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
         r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
         r"Decoder trained on & Measure & " + " & ".join(BENCH) + r" \\", r"\midrule"]
    for i, (name, R, pre) in enumerate(groups):
        for j, (m, mname) in enumerate(MEAS):
            cells = []
            for ds in BENCH:
                v = [R[ds]["extra"][f"{pre}_s{s}"][m]["mean"] for s in range(3)]
                for s in range(3):
                    n = R[ds]["extra"][f"{pre}_s{s}"]["n"]
                    assert n == R[ds]["n"], (pre, ds, n, R[ds]["n"])
                cells.append(f"{num(sum(v) / 3)} ({num(min(v))}, {num(max(v))})")
            first = rf"\multirow{{4}}{{*}}{{\parbox{{3.2cm}}{{{name}}}}}" if j == 0 else ""
            L.append(f"{first} & {mname} & " + " & ".join(cells) + r" \\")
        if i < len(groups) - 1:
            L.append(r"\midrule")
    L += [r"\botrule", r"\end{tabular}", r"}", r"\end{table*}"]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    p = json.load(open(R2 / "dec12_outline_p.json"))
    cl = json.load(open(R2 / "dec12_outline_cluster.json"))
    half = json.load(open(R2 / "dec12_outline_p_half.json"))
    out = Path(args.out)
    (out / "suppl_outline_enc.tex").write_text(enc_table(p, cl), newline="\n")
    (out / "suppl_dec_outline.tex").write_text(dec_table(cl, half), newline="\n")
    # numbers for the text
    for t, src in (("p", p), ("binary", cl), ("logit", cl)):
        for m in ("samba", "selfreformer"):
            e = [src[t][m][ds]["enc"] for ds in BENCH]
            for meas in ("tiou5", "bf", "bf_p", "bf_r"):
                c = [x[meas]["pmean_tuned-sod_tuned"] for x in e]
                print(f"{t:6s} {m:12s} pmean-sod {meas:5s} " + " ".join(f"{x['mean']:+.3f}{'*' if sig(x) else ' '}" for x in c))
            c = [x["bf"]["conf-sod_t128"] for x in e]
            print(f"{t:6s} {m:12s} conf-sod@.5 bf  " + " ".join(f"{x['mean']:+.3f}{'*' if sig(x) else ' '}" for x in c))
    for meas in ("tiou5", "bf", "bf_p", "bf_r"):
        c = [p["p"]["samba"][ds]["rule"][meas] for ds in BENCH]
        print(f"rule samba {meas:5s} " + " ".join(f"{x['mean']:+.3f}{'*' if sig(x) else ' '}" for x in c))
    for name, R, pre in (("b4k", cl["p_dec"]["samba"], "dec_b4k"), ("half", half["p_half"]["samba"], "dec_half"),
                         ("oof", cl["p_dec"]["samba"], "dec_oof"), ("sub", cl["p_dec"]["samba"], "dec_sub")):
        for meas in ("tiou5", "bf", "bf_p"):
            print(f"dec {name:5s} {meas:5s} " + " | ".join(
                " ".join(f"{R[ds]['extra'][f'{pre}_s{s}'][meas]['mean']:+.3f}{'*' if sig(R[ds]['extra'][f'{pre}_s{s}'][meas]) else ' '}"
                         for s in range(3)) for ds in BENCH))


if __name__ == "__main__":
    main()
