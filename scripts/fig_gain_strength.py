"""Figure: the vote's F^max gain over the SOD map against the SOD map's F^max, one panel per benchmark, one marker per
SOD model. Values come from the fuse_eval outputs (unrounded). For the models in the paper's tables
(main_selfreformer.tex, main_samba.tex, suppl_partc.tex), the rounded values are checked against the tables.

  python -I scripts/fig_gain_strength.py --paper <paper dir> [--out fig.pdf]
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42      # TrueType, not Type 3 (Dec 13b reviews)
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
RECENT = ("Samba", "VSCode-S", "VST++-B", "MDSAM")     # the four recent models, zoomed where they overlap
INSET = ("DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS")   # Dec 21b review: DUT-OMRON too
PARTC = ROOT / "archive" / "sod_sam_fusion_prompt" / "import" / "partc"
# label, fuse_eval json, (paper table, block key; None for the main tables)
MODELS = [
    ("Samba", ROOT / "results" / "eval_samba_zoom_5300.json", ("main.tex", 5)),
    ("VSCode-S", PARTC / "eval_partc_vscode.json", ("suppl_partc.tex", "VSCode-S")),
    ("VST++-B", PARTC / "eval_partc_vstpp.json", ("suppl_partc.tex", "VST++-B")),
    ("MDSAM", PARTC / "eval_partc_mdsam.json", ("suppl_partc.tex", "MDSAM")),
    ("SelfReformer", ROOT / "results" / "eval_selfreformer_zoom_5300.json", ("main.tex", 0)),
    ("U$^2$-Net", ROOT / "results" / "eval_u2net_zoom.json", ("suppl_partc.tex", "U$^2$-Net")),
    ("U$^2$-Netp", ROOT / "results" / "eval_u2netp_zoom.json", ("suppl_partc.tex", "U$^2$-Netp")),
]


def from_json(path):
    d = json.loads(Path(path).read_text())["datasets"]
    sod = [d[b]["sod"]["Fmax"] for b in BENCH]
    vote = [[v["Fmax"] for k, v in d[b].items() if k.startswith("v2:")] for b in BENCH]
    assert all(len(v) == 1 for v in vote), f"{path}: expected exactly one vote entry per benchmark"
    return sod, [v[0] for v in vote]


def row_values(tex, label_regex, offset=0):
    """Five three-decimal numbers, from position offset, of the first line matching label_regex."""
    for line in tex.splitlines():
        if re.search(label_regex, line):
            nums = re.findall(r"(?<![\d.])\.\d{3}", line)
            if len(nums) >= offset + 5:
                return [float(x) for x in nums[offset:offset + 5]]
    raise ValueError(f"no row matching {label_regex}")


def from_table(paper, table, key):
    tex = (paper / "tables" / table).read_text(encoding="utf-8")
    blocks = tex.split("\\midrule")
    if isinstance(key, int):                          # main.tex: SelfReformer columns 0-4, Samba 5-9; SOD block first
        return (row_values(blocks[1], r"Fmax", key),
                next(row_values(b, r"Fmax", key) for b in blocks[1:] if "{Tuned" in b))   # not the caption's "Tuned"
    block = next((b for b in blocks if f"{{{key}}}" in b), None)
    if block is None:
        return None
    return row_values(block, r"& SOD map &"), row_values(block, r"& Vote &")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    paper = Path(args.paper)
    models = {}
    for name, path, (table, key) in MODELS:
        s, v = from_json(path)
        t = from_table(paper, table, key)
        if t is None:
            print(f"note: {name} not in {table}, not checked")
        else:
            for got, want in ((s, t[0]), (v, t[1])):
                bad = [(b, round(g, 3), w) for b, g, w in zip(BENCH, got, want) if abs(round(g, 3) - w) > 1e-9]
                assert not bad, f"{name}: json and {table} disagree {bad}"
        models[name] = (s, v)
        print(f"{name:14s} SOD " + " ".join(f"{x:.3f}" for x in s) + " | gain " + " ".join(f"{b - a:+.4f}" for a, b in zip(s, v)))
    markers = ["s", "D", "v", "^", "o", "P", "X"]
    # Okabe-Ito colours (Dec 18 review b: grey half-filled markers were hard to tell apart); recent models blue/green/
    # purple, earlier ones vermillion/orange/black; the paper's two models (Samba, SelfReformer) filled
    colors = ["#0072B2", "#999999", "#009E73", "#CC79A7", "#D55E00", "#E69F00", "#000000"]   # Dec 21b: VSCode-S grey, not sky blue next to Samba
    # 2 x 3 grid at about the text width (6.7 in), so that 8-9 pt text stays legible in print; the 6th cell is the legend
    fig, grid = plt.subplots(2, 3, figsize=(6.7, 4.6))
    axes = grid.ravel()[:len(BENCH)]
    for j, (ax, b) in enumerate(zip(axes, BENCH)):
        for k, (name, (s, v)) in enumerate(models.items()):
            ax.scatter(s[j], (v[j] - s[j]) * 1000, marker=markers[k], s=62 if k in (0, 4) else 46, edgecolors=colors[k], linewidths=1.3,
                       facecolors=colors[k] if k in (0, 4) else "none", label=name if j == 0 else None, zorder=3)
        ax.axhline(0, color="0.6", lw=0.8, zorder=1)
        ax.margins(x=0.17)                     # no marker on the panel edge (wider, Dec 13c; Dec 23 review: U2-Netp)
        ax.set_title(b, fontsize=11.5)
        top = max((v[j] - s[j]) * 1000 for s, v in models.values())   # own y range per panel, so the recent models separate
        ax.set_ylim(-0.08 * top - 0.5, 1.2 * top)
        ax.tick_params(labelsize=9.5)
        ax.grid(alpha=0.25)
        if j >= 3 or j == 2:
            ax.set_xlabel("SOD map $F^{\\max}_\\beta$", fontsize=10.5)
        if j in (0, 3):
            ax.set_ylabel("vote gain ($10^{-3}$)", fontsize=10.5)
    # zoomed inset of the four recent models where their markers overlap (Dec 13 reviews), placed where it covers no
    # marker: candidate boxes in axes fractions, the first that contains no point (with a margin) is used
    fig.canvas.draw()
    recent = [k for k, name in enumerate(models) if name in RECENT]
    for j, (ax, b) in enumerate(zip(axes, BENCH)):
        if b not in INSET:
            continue
        pts = [(s[j], (v[j] - s[j]) * 1000) for s, v in models.values()]
        frac = [ax.transLimits.transform(p) for p in pts]
        box = None
        # the inset's own tick labels (Dec 13b reviews) sit left of and below it, so it starts at >= 0.17 and the
        # free margin on those sides is wider
        for x0, y0 in ((0.2, 0.2), (0.4, 0.2), (0.6, 0.2), (0.2, 0.6), (0.4, 0.6), (0.6, 0.6), (0.4, 0.4), (0.6, 0.4), (0.5, 0.64), (0.62, 0.64)):
            w, h = 0.34, 0.32
            if all(not (x0 - 0.17 < fx < x0 + w + 0.06 and y0 - 0.17 < fy < y0 + h + 0.07) for fx, fy in frac):
                box = (x0, y0, w, h)
                break
        if box is None:
            print(f"note: no free place for the inset on {b}")
            continue
        sub = [pts[k] for k in recent]
        xs, ys = [p[0] for p in sub], [p[1] for p in sub]
        dx, dy = max(xs) - min(xs), max(ys) - min(ys)
        ins = ax.inset_axes(box)
        for k, (name, (s, v)) in enumerate(models.items()):
            if k in recent:
                ins.scatter(s[j], (v[j] - s[j]) * 1000, marker=markers[k], s=50 if k in (0, 4) else 36, edgecolors=colors[k], linewidths=1.1,
                            facecolors=colors[k] if k in (0, 4) else "none", zorder=3)
        ins.set_xlim(min(xs) - 0.22 * dx - 0.001, max(xs) + 0.22 * dx + 0.001)
        ins.set_ylim(min(ys) - 0.3 * dy - 0.8, max(ys) + 0.3 * dy + 0.8)
        ins.xaxis.set_major_locator(MaxNLocator(2))      # its own scale, two ticks per axis
        ins.yaxis.set_major_locator(MaxNLocator(2, integer=True))
        ins.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.3f}".rstrip("0")[1:]))   # .88, not .880 (labels touched)
        ins.tick_params(labelsize=8, length=2, pad=1)
        ins.tick_params(axis="x", labelsize=6.5)      # Dec 23 review g: .88/.89 touched on PASCAL-S
        ind = ax.indicate_inset_zoom(ins, edgecolor="0.5", alpha=1.0, linewidth=0.7)
        for c in getattr(ind, "connectors", ind[1] if isinstance(ind, tuple) else []):   # single solid lines
            c.set_linestyle("-")
            c.set_linewidth(0.6)
    leg = grid.ravel()[-1]
    leg.axis("off")
    h, l = axes[0].get_legend_handles_labels()
    leg.legend(h, l, loc="center", fontsize=10.5, frameon=False, title="SOD model", title_fontsize=10.5)
    fig.tight_layout()
    out = Path(args.out) if args.out else paper / "fig" / "gain_strength.pdf"
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
