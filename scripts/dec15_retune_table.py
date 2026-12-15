"""Dec 15: supplement table of the vote's gain for Samba with the tuning variance (results/dec15_retune/<ds>.json from
dec15_retune_eval.py).

  python -I scripts/dec15_retune_table.py <out .tex>
"""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results" / "dec15_retune"
BENCH = ("DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS")


def f(x):
    return f"{x:+.4f}".replace("0.", ".")


def main():
    rows, K = [], set()
    for ds in BENCH:
        r = json.loads((R / f"{ds}.json").read_text())
        K.add(len(r["retuned_gains"]))
        lo, hi = r["boot_nested"]
        star = "$^{*}$" if lo > 0 else ""
        rows.append(f"{ds} & {f(r['gain_paper'])} & [{f(r['boot_paper'][0])}, {f(r['boot_paper'][1])}] & "
                    f"{f(r['retuned']['min'])} to {f(r['retuned']['max'])} & {f(r['retuned']['mean'])} & "
                    f"{r['retuned']['sd']:.4f}".replace("0.", ".") + f" & [{f(lo)}, {f(hi)}]{star} & "
                    f"{100 * r['nested_p_gt0']:.1f}" + r" \\")
    assert len(K) == 1, K
    k = K.pop()
    L = [r"\begin{table*}[t]",
         r"\caption{The vote's gain in $\Fmax$ over the Samba map with the variation of the tuning included "
         rf"(Sect.~\ref{{m-sec:main_results}} of the paper). The vote's search is repeated on {k} resamples, drawn with "
         r"replacement, of the 5167 tuning images, each with its own search seed. Paper vote, the gain of the vote of "
         r"Table~\ref{m-tab:main} of the paper and its paired bootstrap interval over the benchmark images (as in "
         r"Table~\ref{tab:bootstrap}). Retuned, the full-benchmark gain of the retuned votes. Nested, a paired "
         rf"bootstrap (2000 resamples) that draws one of the {k} retuned votes with each resample of the benchmark "
         r"images, and the share of resamples with a positive gain. $^{*}$ marks a nested interval that excludes zero.}",
         r"\label{tab:suppl_retune}", r"\centering", r"\footnotesize",
         r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{Paper vote} & \multicolumn{3}{c}{Retuned} & \multicolumn{2}{c}{Nested} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-8}",
         r"Benchmark & Gain & 95\% interval & Range & Mean & SD & 95\% interval & $> 0$ (\%) \\", r"\midrule",
         *rows, r"\botrule", r"\end{tabular}", r"\end{table*}", ""]
    Path(sys.argv[1]).write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
