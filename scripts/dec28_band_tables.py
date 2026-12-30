"""Dec 28: tables for SAM's outline in a band around the SOD mask's contour (reviews dec27e M6, dec28a M2-M4).

  tables/suppl_band.tex   (supplement) gain in F over the SOD mask at validation thresholds: SAM's band with both
                          prompts, the box-prompt vote, vote + band, and the controls without SAM (other SOD models'
                          maps in the band, Samba's own map, erosion), benchmarks and held-out sets; SelfReformer
  returns the row of the main results table (tables/main.tex), printed for the caller

Reads results/dec27e/dec27e_band.json (null with Samba's own map), dec27e_band2.json, results/dec28/dec28_band3.json.

  python -I scripts/dec28_band_tables.py <paper dir>
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = Path(sys.argv[1])
B1 = json.loads((ROOT / "results/dec27e/dec27e_band.json").read_text())
B2 = json.loads((ROOT / "results/dec27e/dec27e_band2.json").read_text())
B3 = json.loads((ROOT / "results/dec28/dec28_band3.json").read_text())
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
HELD = ["HRSOD-TE-1k", "UHRSD-TE-1k", "THUR15K"]


def num(r):
    m = r["mean"]
    # Dec 30 (review dec30a r08/r09): a gain that rounds to .000 is given to four decimals, five below .00005, so that
    # no starred cell reads as zero
    d = 3 if abs(m) >= 5e-4 else 4 if abs(m) >= 5e-5 else 5
    s = ".000" if m == 0 else (("$-$" if m < 0 else "$+$") + f"{abs(m):.{d}f}"[1:])
    sig = r["ci"][0] > 0 or r["ci"][1] < 0
    return s + ("$^{*}$" if sig else "")


def row(name, get, sets):
    return name + " & " + " & ".join(num(get(ds)) if get(ds) else "--" for ds in sets) + r" \\"


def b2(run, key):
    return lambda ds: B2["runs"][run]["datasets"].get(ds, {}).get(key)


def b3(key):
    return lambda ds: B3["datasets"].get(ds, {}).get("F", {}).get(key)


def b1(key):
    return lambda ds: B1["datasets"].get(ds, {}).get("F", {}).get(key)


SETS = BENCH + HELD
sec = lambda t: r"\multicolumn{9}{@{}l}{\emph{" + t + r"}} \\"
t = B2["runs"]
rows = [sec("Samba, SAM's outline in the band"),
        row(f"box prompt ($w = {t['samba_box']['w']}$, $\\tau = {t['samba_box']['tau']}$)", b2("samba_box", "band-sod"),
            SETS),
        row(f"our prompt ($w = {t['samba_ours']['w']}$, $\\tau = {t['samba_ours']['tau']}$)",
            b2("samba_ours", "band-sod"), SETS),
        r"\midrule", sec("Samba, the box prompt's vote, alone and with the band around its contour"),
        row("vote", b2("samba_box", "vote-sod"), SETS),
        row("vote and band", b2("samba_box", "voteband-sod"), SETS),
        row(r"\quad minus the vote", b2("samba_box", "voteband-vote"), SETS),
        r"\midrule", sec("Samba, without SAM (tuned in the same way)"),
        row("Samba's own map in the band", b1("self-samba"), SETS),
        row("VSCode-S's map in the band", b3("vscode-samba"), SETS),
        row("VST++-B's map in the band", b3("vstpp-samba"), SETS),
        row("MDSAM's map in the band", b3("mdsam-samba"), SETS),
        row("the three maps averaged", b3("others-samba"), SETS),
        row(f"erosion by {abs(B3['tune']['morph']['r'])} pixel", b3("morph-samba"), SETS),
        row(r"SAM's band $-$ the three maps averaged", b3("sam-others"), SETS),
        r"\midrule", sec("SelfReformer, SAM's outline in the band"),
        row(f"box prompt ($w = {t['selfreformer_box']['w']}$, $\\tau = {t['selfreformer_box']['tau']}$)",
            b2("selfreformer_box", "band-sod"), SETS),
        row(f"our prompt ($w = {t['selfreformer_ours']['w']}$, $\\tau = {t['selfreformer_ours']['tau']}$)",
            b2("selfreformer_ours", "band-sod"), SETS)]
cap = (r"SAM's outline near the contour. Gain in $F$ over the SOD mask at its validation threshold of outputs that keep "
       r"the SOD mask except within $w$ pixels of its contour, where a second map thresholded at $\tau$ decides, with "
       r"$w$ and $\tau$ chosen on MSOD and MSRA-B1K for each row, and of the box prompt's vote with the same band "
       r"around its own contour (no retuning). $^{*}$, the paired 95\% bootstrap interval over images excludes zero. "
       r"``--'', not run (Sect.~\ref{sec:suppl_outline}).")
body = [r"\begin{table*}[t]", r"\caption{" + cap + "}", r"\label{tab:suppl_band}", r"\centering", r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
        r" & \multicolumn{5}{c}{benchmarks} & \multicolumn{3}{c}{held-out} \\",
        r"\cmidrule(lr){2-6}\cmidrule(l){7-9}",
        r" & DUTS & ECSSD & OMRON & PASCAL & HKU & HRSOD & UHRSD & THUR \\", r"\midrule"] + rows + \
       [r"\botrule", r"\end{tabular}\end{adjustbox}", r"\end{table*}", ""]
(PAPER / "tables" / "suppl_band.tex").write_text("\n".join(body), encoding="utf-8")
main_row = ("SAM's outline near the contour, box prompt & " +
            " & ".join(num(b2("selfreformer_box", "band-sod")(ds)) for ds in BENCH) + " & " +
            " & ".join(num(b2("samba_box", "band-sod")(ds)) for ds in BENCH) + r" \\")
print(main_row)
