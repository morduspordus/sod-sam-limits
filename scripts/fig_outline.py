"""Supplement figures for the outline comparison of Table 6 (TVC W3):

  outline_dots.pdf     paired differences SAM's mean probability map - Samba map (both at their tuned thresholds) of
                       the boundary F-measure (tolerance 1-8 px) and the trimap IoU (2-10 px), with 95% bootstrap
                       intervals, per benchmark (results/review2/outline_robust.json)
  outline_overlay.pdf  contours on typical images: the ground truth, the Samba map at its BF-tuned threshold and SAM's
                       mean probability map at its BF-tuned threshold, as Table 6 binarizes them (review2.py: the
                       Samba map min-max normalized, levels >= 128; SAM's mean map on its absolute scale, >= 96).
                       One image per benchmark, the one whose paired BF difference is closest to the benchmark's mean
                       difference, among images where both masks have region IoU >= .8 with the ground truth and the
                       object covers 5% to 60% of the image (so the panel shows an outline difference, not a region
                       error); a square crop of a third of the object's larger side, where the two masks differ most.

  python -I scripts/fig_outline.py --paper <paper dir>
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42      # TrueType, not Type 3 (Dec 13b reviews)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from review_eval import contour, levels
from sodsam import data, pipeline

ROOT = Path(__file__).resolve().parents[1]
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
SHOW = BENCH
COL = {"gt": (0, 200, 0), "sod": (230, 30, 30), "sam": (40, 90, 255)}


def dots(out):
    d = json.loads((ROOT / "results" / "review2" / "outline_robust.json").read_text())["samba"]
    rows = [("BF", [1, 2, 3, 5, 8]), ("tIoU", [2, 3, 5, 10])]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"width_ratios": [5, 4]})
    marks = ["o", "s", "D", "^", "v"]
    for ax, (meas, tols) in zip(axes, rows):
        for j, b in enumerate(BENCH):
            xs = np.arange(len(tols)) + (j - 2) * 0.13
            m = [d[b][f"{meas}@{t}"]["diff"] for t in tols]
            lo = [d[b][f"{meas}@{t}"]["ci"][0] for t in tols]
            hi = [d[b][f"{meas}@{t}"]["ci"][1] for t in tols]
            ax.errorbar(xs, m, yerr=[np.subtract(m, lo), np.subtract(hi, m)], fmt=marks[j], ms=4.5, lw=1, elinewidth=1.4, capsize=2, capthick=1.0,
                        color=plt.cm.tab10(j), label=b)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_xticks(range(len(tols)))
        ax.set_xticklabels([f"{t} px" for t in tols], fontsize=9.5)
        ax.tick_params(axis="y", labelsize=9.5)
        ax.set_title(("boundary F-measure, by tolerance" if meas == "BF" else "trimap IoU, by band width"),
                     fontsize=10.5)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("SAM mean map $-$ Samba map", fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=9.5, frameon=False, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


def pick(ds):
    recs = [r for r in pickle.load(open(ROOT / "results" / "review2" / "p" / f"samba_{ds}.pkl", "rb"))["records"]
            if not r["gt_empty"]]
    diffs = np.array([r["bnd"]["sam_pmean"][96]["bf"] - r["bnd"]["sod"][128]["bf"] for r in recs])
    target = diffs.mean()
    best = None
    for r, df in sorted(zip(recs, diffs), key=lambda t: abs(t[1] - target)):
        if r["bnd"]["sod"][128]["iou"] < .8 or r["bnd"]["sam_pmean"][96]["iou"] < .8:
            continue
        g = data.load_gt(ds, r["id"]).astype(bool)
        if not .05 <= g.mean() <= .6:
            continue
        best = (r["id"], df, target)
        break
    return best


def overlay(out):
    panels = []
    for ds in SHOW:
        id_, df, target = pick(ds)
        scores = pipeline.load_scores("samba", ds, "mask_zoom")
        inp = pipeline.load_inputs("samba", ds, "mask_zoom", id_, scores)
        g = inp["gt"].astype(bool)
        S = levels(inp["sod"]) >= 128
        pm = np.round(np.mean([p.astype(np.float64) for p in inp["probs"]], axis=0)).astype(np.uint8)
        A = pm >= 96
        img = data.load_image(ds, id_).copy()
        assert img.shape[:2] == g.shape == S.shape == A.shape, (ds, id_)
        # zoom: a square of a third of the object's larger side, centred where the two outlines disagree most
        # (largest box-filtered density of S xor A)
        ys, xs = np.nonzero(g)
        side = max(int(max(np.ptp(ys), np.ptp(xs)) / 2), 60)
        h, w = g.shape
        side = min(side, h, w)
        dens = cv2.boxFilter((S ^ A).astype(np.float32), -1, (side, side))
        cy, cx = np.unravel_index(np.argmax(dens), dens.shape)
        y0 = int(np.clip(cy - side // 2, 0, h - side)); x0 = int(np.clip(cx - side // 2, 0, w - side))
        sl = (slice(y0, y0 + side), slice(x0, x0 + side))
        # native pixels (no upsampling); the contour of each mask is its inner boundary, one pixel wide
        im = (img[sl].astype(np.float64) * .6 + 255 * .4).astype(np.uint8)   # lighten so the contours stand out
        for key, M in (("gt", g), ("sod", S), ("sam", A)):
            c = (M & ~cv2.erode(M.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool))[sl]
            im[c] = COL[key]
        panels.append((ds, id_, df, target, im))
        print(f"{ds}: {id_} BF diff {df:+.3f} (mean {target:+.3f})")
    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 1.95))
    for ax, (ds, id_, df, target, im) in zip(axes, panels):
        ax.imshow(im, interpolation="none")
        bf = f"{df:+.3f}".replace("0.", ".").replace("-", "−")   # the paper's style, e.g. -.013
        ax.set_title(f"{ds}\nBF {bf}", fontsize=9)
        ax.axis("off")
    handles = [Line2D([], [], color=np.array(COL[k]) / 255, lw=2, label=lab) for k, lab in
               (("gt", "ground truth"), ("sod", "Samba map, tuned"), ("sam", "SAM mean map, tuned"))]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9.5, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", dpi=300)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True)
    args = ap.parse_args()
    fig = Path(args.paper) / "fig"
    dots(fig / "outline_dots.pdf")
    overlay(fig / "outline_overlay.pdf")


if __name__ == "__main__":
    main()
