"""Figure: where the SOD mask's loss lies, by distance d to the ground-truth contour (<= 3, 3-10, > 10 px), and how
much of each band the band oracle over SAM's three masks could recover (results/review2/report_<sod>.json).
One horizontal bar per benchmark and SOD model, its length the loss 1 - F^max, split into the three bands; the darker
part of each band is the share that the band oracle recovers.

  python -I scripts/fig_far.py --paper <paper dir>
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42      # TrueType, not Type 3 (Dec 13b reviews)
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch

RES = Path(__file__).resolve().parents[1] / "results"
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
MODELS = [("selfreformer", "SelfReformer"), ("samba", "Samba")]
BANDS = [("$d \\leq 3$", [0], "#4C72B0"), ("$3 < d \\leq 10$", [1, 2], "#DD8452"), ("$d > 10$", [3], "#55A868")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rep = {m: json.loads((RES / "review2" / f"report_{m}.json").read_text()) for m, _ in MODELS}
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    y, ticks, labels = 0, [], []
    for b in BENCH:
        for m, name in MODELS:
            ob = rep[m][b]["oracle_band"]
            x = 0.0
            for lab, sl, col in BANDS:
                loss = sum(ob["loss"][j] for j in sl)             # per image, in units of F (sums to 1 - F^max minus the share of empty-GT images)
                rec = sum(ob["band_oracle_gain"][j] for j in sl)
                ax.barh(y, loss, left=x, color=col, alpha=0.35, edgecolor="white", height=0.8)
                ax.barh(y, min(rec, loss), left=x, color=col, alpha=1.0, edgecolor="white", height=0.8)
                # no in-bar labels (Dec 13 reviews): the shares are in Table 8
                x += loss
            ticks.append(y)
            labels.append(f"{b}, {name}")
            y += 1
        y += 0.6
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("loss $1 - F$ of the SOD mask at its $F^{\\max}_\\beta$ threshold", fontsize=11)
    ax.tick_params(axis="x", labelsize=10)
    handles = [Patch(color=c, alpha=0.35, label=lab) for lab, _, c in BANDS]
    # Dec 13b reviews: the recovered part is the darker shade of each band's color, so its swatch shows all three
    labels_ = [h.get_label() for h in handles] + ["darker: band oracle recovers"]
    handles.append(tuple(Patch(color=c, alpha=1.0) for _, _, c in BANDS))
    # the rows above DUT-OMRON end before .1, so the legend goes in the upper right, inside the axes (Dec 13c)
    ax.legend(handles, labels_, fontsize=9.5, loc="upper right", frameon=False,
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)})
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("0.3")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    out = Path(args.out) if args.out else Path(args.paper) / "fig" / "far_bands.pdf"
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
