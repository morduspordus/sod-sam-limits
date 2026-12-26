"""Dec 27 (reviews dec26b item 4): Table S-controls at validation thresholds (tables/controls_val.tex).

Sources: results/dec27_valctrl/models.json (the vote, the fusion head nested over runs, the SAM-free null votes),
results/dec27_valctrl/retune.json (the vote nested over its retunings), results/dec27_valctrl/tta.json (the test-time
mean), results/dec26_measures/measures.json (the Samba map at its validation threshold, the dense CRF of the main table),
results/dec9/eval_samba_null_{perm,tta}.json (the null votes with SAM's masks of another image and with Samba's own
variants: binary, so their F at any threshold is their F^max, compared here with the Samba map at its threshold).

  python -I scripts/dec27_ctrl_val_table.py <paper dir>
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = Path(sys.argv[1])
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
R = ROOT / "results"
mod = json.loads((R / "dec27_valctrl" / "models.json").read_text())
ret = json.loads((R / "dec27_valctrl" / "retune.json").read_text())["datasets"]
tta = json.loads((R / "dec27_valctrl" / "tta.json").read_text())["datasets"]
meas = json.loads((R / "dec26_measures" / "measures.json").read_text())["models"]["samba"]["datasets"]


def n(x, d=3):
    if abs(x) < 0.5 * 10 ** -d:
        return "." + "0" * d
    s = f"{x:+.{d}f}"
    return ("$-$" if s[0] == "-" else "+") + s[2:]


def num(x):
    """three decimals, four when three would show .000 or a sign-ambiguous value"""
    return n(x, 4) if abs(x) < .001 else n(x)


def ci(c):
    star = "$^{*}$" if c[0] > 0 or c[1] < 0 else ""
    w = lambda x: n(x, 5) if abs(x) < 5e-5 else n(x, 4)                        # intervals with four decimals
    return f"[{w(c[0])}, {w(c[1])}]{star}"


def null_val(tag):
    d = json.loads((R / "dec9" / f"eval_samba_null_{tag}.json").read_text())["datasets"]
    out = []
    for ds in BENCH:
        vk = [k for k in d[ds] if k.startswith("v2:")]
        assert len(vk) == 1
        assert abs(d[ds]["sod"]["Fmax"] - meas[ds]["rows"]["sod"]["Fmax"]) < 1e-9
        out.append(d[ds][vk[0]]["Fmax"] - meas[ds]["rows"]["sod"]["Ftune"])
    return out


S = mod["models"]["samba"]
rows = [r"Samba map ($F$ at its threshold) & " + " & ".join(f"{meas[ds]['rows']['sod']['Ftune']:.3f}"[1:] for ds in BENCH) + r" \\",
        r"\multicolumn{6}{@{}l}{\emph{Our probes}} \\",
        "Tuned vote & " + " & ".join(num(S[ds]["gain"]) for ds in BENCH) + r" \\",
        r"\quad 95\% interval & " + " & ".join(ci(S[ds]["gain_ci"]) for ds in BENCH) + r" \\",
        r"\quad nested, retuned votes & " + " & ".join(ci(ret[ds]["boot_nested"]) for ds in BENCH) + r" \\",
        "Fusion head, mean of 3 runs & " + " & ".join(num(mod["heads"]["samba"][ds]["gain"]) for ds in BENCH) + r" \\",
        r"\quad nested, training runs & " + " & ".join(ci(mod["heads"]["samba"][ds]["nested_ci"]) for ds in BENCH) + r" \\",
        r"\multicolumn{6}{@{}l}{\emph{Vote retuned with other masks in place of SAM's}} \\",
        "SAM's masks of another image & " + " & ".join(num(x) for x in null_val("perm")) + r" \\",
        "Samba's flipped and resized maps & " + " & ".join(num(x) for x in null_val("tta")) + r" \\",
        "3 SOD models without SAM & " + " & ".join(num(mod["nulls"]["gc_null_ens2"][ds]["gain"]) for ds in BENCH) + r" \\",
        r"\quad share of the vote's gain & " + " & ".join(f"{100 * mod['nulls']['gc_null_ens2'][ds]['share']:.0f}\\%".replace("-", "$-$") for ds in BENCH) + r" \\",
        r"\multicolumn{6}{@{}l}{\emph{Without SAM}} \\",
        "Dense CRF of Table~\\ref{m-tab:main} & " + " & ".join(num(meas[ds]["diff"]["crf-sod"]["Ftune"][0]) for ds in BENCH) + r" \\",
        r"\quad 95\% interval & " + " & ".join(ci(meas[ds]["diff"]["crf-sod"]["Ftune"][1:]) for ds in BENCH) + r" \\",
        "Test-time mean of Samba's maps & " + " & ".join(num(tta[ds]["gain"]) for ds in BENCH) + r" \\",
        r"\quad 95\% interval & " + " & ".join(ci(tta[ds]["ci"]) for ds in BENCH) + r" \\"]
cap = (r"The controls of Table~\ref{tab:controls} at validation thresholds, as the change in $F$ over the Samba map, "
       r"each soft output (the Samba map, the head's runs, the dense CRF, and the test-time mean) binarized at the "
       r"threshold that maximizes its mean $F$ over MSOD and MSRA-B1K. The votes and the null votes are binary, so "
       r"their $F$ is that of Table~\ref{tab:controls} and only the Samba map's changes, and the differences between "
       r"two votes (``SAM $-$ these'' there) are the same. Paired 95\% bootstrap intervals over images (2000 resamples), "
       r"$^{*}$ where they exclude zero, nested ones also drawing one of the retuned votes or one of the head's runs. "
       r"The dense CRF is the one of Table~\ref{m-tab:main} of the paper (tuned on the tuning images), not the one with "
       r"the vote's search budget. Values below .001, and the intervals, are given with four decimals.")
body = [r"\begin{table*}[t]", r"\caption{" + cap + "}", r"\label{tab:controls_val}", r"\centering", r"\footnotesize",
        r"\setlength{\tabcolsep}{2pt}", r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lccccc@{}}",
        r"\toprule", r" & DUTS-TE & ECSSD & OMRON & PASCAL & HKU-IS \\", r"\midrule"] + rows + \
       [r"\botrule", r"\end{tabular}\end{adjustbox}", r"\end{table*}", ""]
(PAPER / "tables" / "controls_val.tex").write_text("\n".join(body), encoding="utf-8")
print("\n".join(body))
