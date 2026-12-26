"""Dec 26 (reviews dec26 items 1-2): the room figure (fig/room_ladder.pdf) at validation thresholds and with both prompts.

Gain in F over the Samba map, each map binarized at its threshold from MSOD + MSRA-B1K (binary maps as they are), per
benchmark, rung by rung, in two panels: our prompt (top) and the box prompt (bottom). Error bars: the 95% bootstrap
interval of the gain (nested over runs for the second protocol's rungs, results/dec26_rungs/rungs.json; for the first
protocol's vote and head over images, the head's per-image F averaged over its three runs,
results/dec26_measures/measures.json). Rungs: the vote, our head, the DUTS-TR head with SAM's masks, with SAM's
embedding too, SAM's decoder adapted on MSRA-B4K, on DUTS-TR, and with LoRA on DUTS-TR.

  python -I scripts/dec26_fig_ladder.py --out <paper>/fig/room_ladder.pdf
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
COLORS = ["#0072B2", "#009E73", "#D55E00", "#CC79A7", "#E69F00"]
MARKERS = ["o", "s", "D", "^", "v"]
RUNGS = [("vote", "vote"), ("head", "head"), ("oof", "head, DUTS-TR"), ("oofemb", "+ SAM\nembedding"),
         ("dec4k", "decoder\nMSRA-B4K"), ("dec", "decoder\nDUTS-TR"), ("lora", "decoder+LoRA\nDUTS-TR")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rg = json.loads((ROOT / "results" / "dec26_rungs" / "rungs.json").read_text())["datasets"]
    ms = json.loads((ROOT / "results" / "dec26_measures" / "measures.json").read_text())["models"]["samba"]["datasets"]

    def gain(ds, key, p2):
        k = key + ("_p2" if p2 else "")
        if key in ("vote", "head"):                     # first protocol: measures.json (head: three runs)
            d = ms[ds]["diff"][f"{k}-sod"]["Ftune"]
            return d[0], d[1], d[2]
        v = rg[ds]["ftune"][f"{k}-sod"]
        return v["mean"], v["ci"][0], v["ci"][1]

    fig, axes = plt.subplots(2, 1, figsize=(6.7, 4.8), sharex=True, sharey=True)
    for ax, p2, title in ((axes[0], False, "our prompt"), (axes[1], True, "box prompt")):
        for j, b in enumerate(BENCH):
            xs, ys, lo, hi = [], [], [], []
            for i, (key, _) in enumerate(RUNGS):
                m, a, c = gain(b, key, p2)
                xs.append(i + (j - 2) * 0.12)
                ys.append(m * 1000)
                lo.append((m - a) * 1000)
                hi.append((c - m) * 1000)
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt=MARKERS[j], color=COLORS[j], ms=4.5, capsize=0, elinewidth=1.0,
                        label=b if not p2 else None)
        ax.axhline(0, color="0.5", lw=0.7)
        ax.axvline(1.5, color="0.75", lw=0.7, ls="--")
        ax.set_ylabel("gain in $F$ (val.), $\\times 10^{-3}$", fontsize=8)
        ax.text(-0.45, 0.80, title, transform=ax.get_xaxis_transform(), fontsize=8, va="top", fontweight="bold")
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", color="0.92", lw=0.6)
    axes[1].set_xticks(range(len(RUNGS)))
    axes[1].set_xticklabels([t for _, t in RUNGS], fontsize=7)
    for ax in axes:
        ax.text(0.5, 0.97, "frozen probes,\nour tuning images", transform=ax.get_xaxis_transform(), fontsize=6.5,
                va="top", ha="center", color="0.4")
        ax.text(4.0, 0.97, "fusions with a frozen SAM and adapted SAMs, trained on DUTS-TR or MSRA-B4K",
                transform=ax.get_xaxis_transform(), fontsize=6.5, va="top", ha="center", color="0.4")
    axes[0].legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.22), frameon=False)
    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
