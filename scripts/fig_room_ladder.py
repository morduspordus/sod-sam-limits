"""Figure: the room left for Samba, rung by rung (Dec 23 review, major 5: a figure in place of Table room's prose).
Gain in F^max over the Samba map per benchmark for the frozen probes, the frozen-SAM heads trained on DUTS-TR, the
adapted SAMs, and the per-image oracle over SAM's prompted masks, with the run-to-run SD of each rung as an error bar.
The values are parsed from the paper's tables/room.tex (three-decimal F^max and the SD column), so the figure and the
table cannot disagree; the parse is checked against the row labels.

  python -I scripts/fig_room_ladder.py --paper <paper dir> [--out fig.pdf]
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt

BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
# (row label in tables/room.tex, tick label)
RUNGS = [("tuned vote", "vote"), ("fusion head", "head"),
         ("head, DUTS-TR, out-of-fold maps", "head, DUTS-TR\nout-of-fold"), ("\\quad with SAM's image embedding", "+ SAM\nembedding"),
         ("decoder, MSRA-B4K", "decoder\nMSRA-B4K"), ("decoder, DUTS-TR, out-of-fold maps", "decoder\nDUTS-TR"),
         ("decoder and LoRA, DUTS-TR, out-of-fold maps", "decoder+LoRA\nDUTS-TR"),
         ("best of Samba map and SAM's prompted masks", "oracle")]
COLORS = ["#0072B2", "#009E73", "#D55E00", "#CC79A7", "#E69F00"]
MARKERS = ["o", "s", "D", "^", "v"]


def parse(tex):
    rows = {}
    for line in tex.splitlines():
        if "&" not in line or "\\\\" not in line:
            continue
        cells = [c.strip() for c in line.split("\\\\")[0].split("&")]
        nums = []
        for c in cells[1:]:
            m = re.match(r"^\.(\d{3})$", c)
            nums.append(float("." + m.group(1)) if m else None)
        rows[cells[0]] = nums
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows = parse((Path(args.paper) / "tables" / "room.tex").read_text(encoding="utf-8"))
    base = rows["Samba map"]
    assert len(base) == 6 and all(v is not None for v in base[:5]), base
    fig, ax = plt.subplots(figsize=(6.7, 3.0))
    for j, b in enumerate(BENCH):
        xs, ys, es = [], [], []
        for i, (label, _) in enumerate(RUNGS):
            r = rows[label]
            assert r[j] is not None, (label, b)
            xs.append(i + (j - 2) * 0.11)
            ys.append((r[j] - base[j]) * 1000)
            es.append(r[5] * 1000 if r[5] is not None else 0)
        ax.errorbar(xs, ys, yerr=es, fmt=MARKERS[j], color=COLORS[j], ms=5, capsize=2, lw=0.9, label=b)
        print(b, " ".join(f"{y:+.0f}" for y in ys))
    ax.axhline(0, color="0.5", lw=0.8)
    for x in (1.5, 3.5, 6.5):
        ax.axvline(x, color="0.85", lw=0.8, zorder=0)
    ax.set_xticks(range(len(RUNGS)))
    ax.set_xticklabels([t for _, t in RUNGS], fontsize=8)
    ax.set_ylabel("gain over Samba ($10^{-3}$ $F^{\\max}_\\beta$)", fontsize=9)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, ncol=5, loc="upper left", frameon=False)
    top = max(((rows[RUNGS[-1][0]][j] - base[j]) * 1000) for j in range(5))
    ax.set_ylim(-6, top + 9)
    fig.tight_layout()
    out = Path(args.out) if args.out else Path(args.paper) / "fig" / "room_ladder.pdf"
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
