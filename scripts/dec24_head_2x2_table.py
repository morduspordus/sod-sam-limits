"""Dec 24: tables/head2x2.tex of the paper from results/dec24_head_2x2/head_2x2.json (scripts/dec24_head_2x2.py).

  python -I scripts/dec24_head_2x2_table.py <paper dir>
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETS = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
r = json.loads((ROOT / "results" / "dec24_head_2x2" / "head_2x2.json").read_text())["datasets"]


def num(x, bound=False):
    s = f"{x:+.3f}".replace("+0.", "+.").replace("-0.", "$-$.")
    if s in ("+.000", "$-$.000"):
        # an interval bound that rounds to zero gets four decimals, so its sign shows (as tables/bootstrap.tex)
        return f"{x:+.4f}".replace("+0.", "+.").replace("-0.", "$-$.") if bound else ".000"
    return s


def cell(k, ds):
    v = r[ds][k]
    lo, hi = v["nested95"]
    star = "$^{*}$" if lo > 0 or hi < 0 else ""
    return f"{num(v['mean'])}{star}", f"\\scriptsize[{num(lo, True)}, {num(hi, True)}]"


ROWS = [
    ("\\multicolumn{6}{@{}l}{\\emph{Gain over the Samba map}} \\\\", None),
    ("MSRA-B4K, without SAM's embedding", "gain_msra"),
    ("MSRA-B4K, with SAM's embedding", "gain_msra_emb"),
    ("DUTS-TR, without SAM's embedding", "gain_dtr"),
    ("DUTS-TR, with SAM's embedding", "gain_dtr_emb"),
    ("\\midrule\n\\multicolumn{6}{@{}l}{\\emph{Paired differences}} \\\\", None),
    ("DUTS-TR $-$ MSRA-B4K, without embedding", "data_noemb"),
    ("DUTS-TR $-$ MSRA-B4K, with embedding", "data_emb"),
    ("embedding, MSRA-B4K", "emb_msra"),
    ("embedding, DUTS-TR", "emb_dtr"),
    ("interaction", "interaction"),
]
L = [r"""\begin{table*}[t]
\caption{The fusion head for Samba by training data and input ($\Fmax$ gain, means of three runs per cell, nested 95\% bootstrap intervals below, each resample drawing one run per cell). MSRA-B4K uses the released Samba's maps, DUTS-TR the out-of-fold maps, and every cell selects its epoch on MSOD and MSRA-B1K. ``Embedding'' is the head with SAM's frozen image embedding minus the head without it, and the interaction is the DUTS-TR difference with the embedding minus that without it. $^{*}$, the interval excludes zero. The 45 intervals are not corrected for multiple comparisons, and they come from their own resamples, so they can differ by .001 from those of the same head in Table~\ref{tab:controls}.}
\label{tab:head2x2}
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lccccc@{}}
\toprule
 & DUTS-TE & ECSSD & DUT-OMRON & PASCAL-S & HKU-IS \\
\midrule"""]
for label, k in ROWS:
    if k is None:
        L.append(label)
        continue
    cs = [cell(k, ds) for ds in SETS]
    L.append(label + " & " + " & ".join(c[0] for c in cs) + " \\\\")
    L.append(" & " + " & ".join(c[1] for c in cs) + " \\\\[2pt]")
L.append(r"""\botrule
\end{tabular}\end{adjustbox}
\end{table*}
""")
out = Path(sys.argv[1]) / "tables" / "head2x2.tex"
out.write_text("\n".join(L), encoding="utf-8")
print("wrote", out)
