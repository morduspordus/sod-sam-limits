"""Supplement additions of the Dec 11b round.

  1. tables/suppl_beta1.tex: F^max at beta^2 = 1 of the SOD map, the paper's vote (tuned for beta^2 = 0.3) and the
     vote retuned for beta^2 = 1 (tune2.py with SODSAM_BETA2=1), with paired bootstrap differences
     (results/dec11/eval_<model>_beta1.json, results/dec11/beta1_<model>.json).
  2. The rows of the fine-tuned decoder trained on 3950 random DUTS-TR images (out-of-fold maps, three seeds,
     finetune_sam_decoder.py --subset 3950 --subset-seed 0), printed in the layout of tables/suppl_oof.tex
     (results/dec11/samba_oof_sub3950_s<seed>.json and _boot.json), and the epoch selected in each run.

  python scripts/dec11b_tables.py --paper <paper dir>
"""
import argparse
import json
import pathlib

ap = argparse.ArgumentParser()
ap.add_argument("--paper", required=True)
args = ap.parse_args()
RES = pathlib.Path(__file__).resolve().parents[1] / "results" / "dec11"
T = pathlib.Path(args.paper) / "tables"
DS = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
PAPER = "v2:results/tune2/{m}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json"
RETUNED = "v2:results/tune2/{m}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all_beta1.json"


def num(x):
    s = f"{x:.3f}"
    return s[1:] if s.startswith("0") else s


def sgn(x):
    r = round(x, 3)
    if abs(r) < 5e-4:
        return ".000"
    return ("+" if r > 0 else "$-$") + f"{abs(r):.3f}"[1:]


def diff(b, stack=False):
    star = "$^{*}$" if b["F_ci"][0] > 0 or b["F_ci"][1] < 0 else ""
    lo, hi = b["F_ci"]
    if stack:                   # interval under the difference (keeps Table S9 within the text width)
        return f"\\begin{{tabular}}[t]{{@{{}}c@{{}}}}{sgn(b['F_diff'])}{star} \\\\ {{\\scriptsize [{sgn(lo)}, {sgn(hi)}]}}\\end{{tabular}}"
    return f"{sgn(b['F_diff'])}{star} {{\\scriptsize [{sgn(lo)}, {sgn(hi)}]}}"


# 1. beta^2 = 1
lines = [r"\begin{table*}[t]",
         r"\caption{The vote retuned for $\beta^2 = 1$ ($F^{\max}$ with $\beta^2 = 1$). The paper's vote is tuned for $\Fmax$ ($\beta^2 = 0.3$). The retuned vote uses the same search, on the same images (MSOD, MSRA-B1K, and MSRA-B4K), with $F^{\max}$ at $\beta^2 = 1$ as its objective. Rows ``$-$'': difference with its paired 95\% bootstrap interval (2000 resamples), $^{*}$: the interval excludes zero.}",
         r"\label{tab:suppl_beta1}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
         r" & DUTS-TE & ECSSD & OMRON & PASCAL & HKU-IS \\", r"\midrule"]
for i, (m, name) in enumerate((("samba", "Samba"), ("selfreformer", "SelfReformer"))):
    ev = json.loads((RES / f"eval_{m}_beta1.json").read_text())["datasets"]
    bt = json.loads((RES / f"beta1_{m}.json").read_text())
    if i:
        lines.append(r"\midrule")
    for label, key in (("SOD map", "sod"), ("tuned vote (paper)", PAPER.format(m=m)), ("vote retuned for $\\beta^2 = 1$", RETUNED.format(m=m))):
        lines.append(f"{name}, {label} & " + " & ".join(num(ev[d][key]["Fmax"]) for d in DS) + r" \\")
    for label, k in (("paper's vote $-$ SOD map", "p-sod"), ("retuned vote $-$ SOD map", "b-sod"), ("retuned vote $-$ paper's vote", "b-p")):
        lines.append(f"\\quad {label} & " + " & ".join(diff(bt[f"{k}/{d}"], stack=True) for d in DS) + r" \\")
lines += [r"\botrule", r"\end{tabular}", r"\end{table*}"]
(T / "suppl_beta1.tex").write_bytes(("\r\n".join(lines) + "\r\n").encode("utf-8"))
print("wrote", T / "suppl_beta1.tex")

# 2. 3950-image decoder rows
DS6 = DS + ["SOC-Val"]
runs = [json.loads((RES / f"samba_oof_sub3950_s{s}.json").read_text()) for s in range(3)]
boots = [json.loads((RES / f"samba_oof_sub3950_s{s}_boot.json").read_text()) for s in range(3)]
for s, r in enumerate(runs):
    vals = [(e["epoch"], sum(v["Fmax"] * v["n"] for v in e["val"].values()) / sum(v["n"] for v in e["val"].values()),
             sum(v["Fmax"] for v in e["val"].values()) / len(e["val"])) for e in r["log"] if e["epoch"] >= 0]
    best = min(vals, key=lambda t: min(abs(t[1] - r["best_val_F"]), abs(t[2] - r["best_val_F"])))
    print(f"run {s + 1}: subset seed {r['args']['subset_seed']}, seed {r['args']['seed']}, selected epoch {best[0] + 1} (0-based {best[0]})")
mean = [sum(r["test"][d]["Fmax"] for r in runs) / 3 for d in DS6]
mgain = [sum(b[f"x-sod/{d}"]["F_diff"] for b in boots) / 3 for d in DS6]
star = lambda b: "$^{*}$" if b["F_ci"][0] > 0 or b["F_ci"][1] < 0 else ""
rows = ["fine-tuned decoder, 3950 DUTS-TR images, out-of-fold maps & " + " & ".join(num(runs[0]["test"][d]["Fmax"]) for d in DS6) + r" \\",
        r"\quad $-$ Samba map & " + " & ".join(diff(boots[0][f"x-sod/{d}"]) for d in DS6) + r" \\",
        r"\quad mean of 3 runs & " + " & ".join(num(x) for x in mean) + r" \\",
        r"\quad mean $-$ SOD map & " + " & ".join(sgn(x) for x in mgain) + r" \\",
        r"\quad runs 2 / 3 $-$ SOD map & " + " & ".join(
            f"{sgn(boots[1][f'x-sod/{d}']['F_diff'])}{star(boots[1][f'x-sod/{d}'])} / {sgn(boots[2][f'x-sod/{d}']['F_diff'])}{star(boots[2][f'x-sod/{d}'])}" for d in DS6) + r" \\"]
print("\n".join(rows))
