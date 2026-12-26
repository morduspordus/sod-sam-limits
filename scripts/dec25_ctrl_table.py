"""Dec 25: the supplement's table of the DINOv2 and fresh-decoder controls (tables/suppl_ctrl.tex) from
results/dec25_ctrl_compare/ctrl_compare.json (scripts/dec25_ctrl_compare.py)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = Path(sys.argv[1])
d = json.loads((ROOT / "results" / "dec25_ctrl_compare" / "ctrl_compare.json").read_text())["datasets"]
SETS = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS", "HRSOD-TE-1k", "UHRSD-TE-1k", "THUR15K"]
SHORT = ["DUTS", "ECSSD", "OMRON", "PASCAL", "HKU", "HRSOD", "UHRSD", "THUR"]
assert list(d) == SETS, list(d)
GAINS = [("dino-sod", "Head, DINOv2 embedding"), ("oofemb-sod", "Head, SAM's embedding"), ("oof-sod", "Head, no embedding"),
         ("fresh-sod", "LoRA, re-initialized decoder"), ("lora-sod", "LoRA, SAM's decoder"), ("dec-sod", "SAM's decoder alone")]
DIFFS = [("dino-oofemb", "DINOv2 $-$ SAM's embedding"), ("dino-oof", "DINOv2 $-$ no embedding"),
         ("oofemb-oof", "SAM's embedding $-$ none"), ("fresh-lora", "Re-initialized $-$ SAM's decoder"),
         ("fresh-dec", "Re-initialized + LoRA $-$ decoder alone")]


def cell(v):
    s = f"{v['mean']:+.4f}".replace("+0.", "+.").replace("-0.", "$-$.")
    if abs(v["mean"]) < 5e-5:
        s = ".0000"
    elif s.startswith("+"):
        s = "$+$" + s[1:]
    sig = v["ci"][0] > 0 or v["ci"][1] < 0
    return s + ("$^{*}$" if sig else "")


def num(x):
    s = f"{x:+.3f}"
    return ("$-$" if s[0] == "-" else "$+$") + s[2:] if abs(x) >= 5e-4 else ".000"


def ci(v):
    return r"{\scriptsize [" + num(v["ci"][0]) + ", " + num(v["ci"][1]) + "]}"


rows = []
for meas, title in (("fmax", r"$\Fmax$"), ("ftune", "validation thresholds")):
    rows.append(r"\multicolumn{9}{@{}l}{\emph{Gain over the Samba map, " + title + r"}} \\")
    for k, name in GAINS:
        rows.append(name + " & " + " & ".join(cell(d[s][meas][k]) for s in SETS) + r" \\")
    rows.append(r"\multicolumn{9}{@{}l}{\emph{Paired differences, " + title + r"}} \\")
    for k, name in DIFFS:
        rows.append(name + " & " + " & ".join(cell(d[s][meas][k]) for s in SETS) + r" \\")
        rows.append(r"\quad {\scriptsize 95\% interval} & " + " & ".join(ci(d[s][meas][k]) for s in SETS) + r" \\")
    if meas == "fmax":
        rows.append(r"\midrule")
cap = (r"The DINOv2 and re-initialized decoder controls for Samba (Sect.~\ref{sec:suppl_ctrl}), on the five benchmarks "
       r"and the three held-out sets. Heads trained on DUTS-TR with Samba's out-of-fold maps and SAM's masks, with "
       r"DINOv2's, SAM's, or no image embedding, and SAM adapted on the same data with LoRA and either its pretrained "
       r"or a re-initialized mask decoder, or with its pretrained decoder alone. Means of three runs each, scored by "
       r"$\Fmax$ and at each map's validation threshold (Sect.~\ref{sec:suppl_heldout}). $^{*}$, the 95\% bootstrap "
       r"interval over images, nested over runs (2000 resamples), excludes zero. Below each paired difference, its 95\% interval (bounds rounded to .001). Of the differences "
       r"between DINOv2's and SAM's embedding and between the re-initialized and SAM's decoder, only the first on "
       r"HKU-IS under $\Fmax$ lies within $\pm .002$ ([$-$.0017, $+$.0016]). Not corrected for multiple comparisons.")
body = "\n".join([r"\begin{table*}[t]", r"\caption{" + cap + "}", r"\label{tab:suppl_ctrl}", r"\centering", r"\footnotesize",
                  r"\setlength{\tabcolsep}{2pt}",
                  r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}l" + "c" * 8 + "@{}}", r"\toprule",
                  " & " + " & ".join(SHORT) + r" \\", r"\midrule"] + rows +
                 [r"\botrule", r"\end{tabular}\end{adjustbox}", r"\end{table*}", ""])
(PAPER / "tables" / "suppl_ctrl.tex").write_text(body, encoding="utf-8")
print(body)
