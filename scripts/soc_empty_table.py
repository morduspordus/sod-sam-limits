"""Supplementary table: false positives on the 600 SOC validation images without a salient object
(results/dec10/soc_empty/soc_empty_fp.json from soc_empty_fp.py, jobs/dec10/soc_empty_{gpu,cpu}.sbatch).

  python scripts/soc_empty_table.py --paper ../../Papers/VisualComputer2026
"""
import argparse
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results" / "dec10" / "soc_empty" / "soc_empty_fp.json"
NAME = {"samba": "Samba", "selfreformer": "SelfReformer"}
METH = [("sod", "SOD map"), ("sam_conf", "SAM, most confident mask"), ("vote", "tuned vote"), ("head", "fusion head")]


def f3(v):
    return f"{v:.3f}"[1:] if v < 1 else f"{v:.2f}"


def sg(v):
    r = round(v, 3)
    return ".000" if r == 0 else ("+" if r > 0 else "$-$") + f"{abs(r):.3f}"[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True)
    args = ap.parse_args()
    d = json.loads(R.read_text())
    rows = []
    for m in ("samba", "selfreformer"):
        r = d[m]
        assert r["n_empty"] == 600
        for k in ("sod", "sam_conf", "vote", "head"):                # the scoring path reproduces Table S13's Fmax
            a, b = r["check1_fmax_salient"][k]
            assert abs(a - b) < 1e-9, (m, k)
        assert all(v["images_differing"] == 0 for v in r["check3_valchk"].values()), m
        s, bs = r["summary"], r["bootstrap"]
        for k, lab in METH:
            cells = []
            for b in ("half", "fmax"):
                c = f"{f3(s[k]['fp_' + b])} / {s[k]['gt1_' + b]:.2f}".replace("0.", ".")
                if k != "sod":
                    x = bs[f"{k}-sod/fp_{b}"]
                    st = r"$^{*}$" if x["ci"][0] > 0 or x["ci"][1] < 0 else ""
                    c += f" ({sg(x['diff'])}{st})"
                cells.append(c)
            rows.append(f"{NAME[m]}, {lab} & " + " & ".join(cells) + r" \\")
        if m == "samba":
            rows.append(r"\midrule")
    cap = (r"False positives on the 600 SOC validation images without a salient object (empty ground truth), which "
           r"Table~\ref{tab:suppl_soc} leaves out, with the same frozen pipeline. Entries: the mean fraction of the image "
           r"marked salient / the share of images with more than 1\% of the image marked, and in parentheses the paired "
           r"difference in marked fraction from the SOD map ($^{*}$: its 95\% bootstrap interval over images excludes "
           r"zero). ``One half'' binarizes the map at 128/255. ``$\Fmax$ threshold'' normalizes each map to its maximum, as "
           r"the evaluator does, and uses the threshold of the method's $\Fmax$ on the 600 images with a salient object. "
           r"The vote and SAM's mask are binary, so the two columns agree for them.")
    lines = [r"\begin{table*}[t]", r"\caption{" + cap + "}", r"\label{tab:suppl_soc_empty}", r"\centering",
             r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}lcc@{}}", r"\toprule", r" & One half & $\Fmax$ threshold \\", r"\midrule"]
    lines += rows + [r"\botrule", r"\end{tabular}", r"\end{table*}"]
    (Path(args.paper) / "tables" / "suppl_soc_empty.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote suppl_soc_empty.tex")


if __name__ == "__main__":
    main()
