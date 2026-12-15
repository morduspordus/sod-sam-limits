"""Dec 15 (second CVIU review, M1): do small fragments and holes cause SAM's boundary-F deficit against Samba?

Maps and thresholds exactly as Table 6 of the paper (review2.py, report_samba.json thr_tuned): the Samba map on the
levels scale at its tuned thresholds (BF 128, tIoU 96) and SAM's mean probability map (mean of the three zoom-in
probability maps) at its tuned thresholds (BF 96, tIoU 64). Each binary mask P is then cleaned at a size s
(fraction of the image area): connected components of P (8-connected) and of its complement (holes, 4-connected,
not touching the image border) smaller than s * H * W are removed / filled. s = 0 is the uncleaned mask (must
reproduce Table 6). Per benchmark (images with a non-empty ground truth):

  mean tIoU5, BF, BF precision and recall of both maps at each s, and the paired difference SAM - Samba with a
  95% bootstrap interval (2000 resamples, rng 0); also the share of each map's contour pixels farther than the BF
  tolerance from the ground-truth contour ("off" pixels) that lie on removed components or filled holes.

  python -I scripts/dec15_fragments.py [--workers 12] [--table <path> ...]
"""
import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import numpy as np

from review_eval import BF_TOL, boundary_scores, contour, dist_to, levels
from sodsam import data, pipeline

BENCH = ("DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS")
SIZES = (0.0, 0.001, 0.005, 0.02)
THR = {"sod": {"bf": 128, "tiou5": 96}, "sam": {"bf": 96, "tiou5": 64}}
OUT = Path(__file__).resolve().parents[1] / "results" / "dec15"
MEAS = ("tiou5", "bf", "bf_p", "bf_r")


def clean(P, s):
    """P without components smaller than s * area and with holes smaller than s * area filled; also the mask of
    the changed pixels."""
    if s == 0:
        return P, np.zeros(P.shape, bool)
    a = s * P.size
    n, lab, st, _ = cv2.connectedComponentsWithStats(P.astype(np.uint8), connectivity=8)
    small = np.zeros(n, bool)
    small[1:] = st[1:, cv2.CC_STAT_AREA] < a
    Q = P & ~small[lab]
    n, lab, st, _ = cv2.connectedComponentsWithStats((~Q).astype(np.uint8), connectivity=4)
    H, W = P.shape
    border = np.zeros(n, bool)
    border[np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))] = True
    hole = np.zeros(n, bool)
    hole[1:] = (st[1:, cv2.CC_STAT_AREA] < a) & ~border[1:]
    Q = Q | (hole[lab] & ~Q)
    return Q, P ^ Q


def _image(id_, ds, scores):
    inp = pipeline.load_inputs("samba", ds, "mask_zoom", id_, scores)
    G = inp["gt"].astype(bool)
    if not G.any():
        return None
    dG = dist_to(contour(G))
    sod = levels(inp["sod"])
    pm = np.round(np.mean([p.astype(np.float64) for p in inp["probs"]], axis=0)).astype(np.uint8)
    out = {}
    for name, m in (("sod", sod), ("sam", pm)):
        for meas_thr in ("bf", "tiou5"):
            P0 = m >= THR[name][meas_thr]
            for s in SIZES:
                P, changed = clean(P0, s)
                b = boundary_scores(P, G, dG)
                key = (name, meas_thr, s)
                if meas_thr == "bf":
                    off0 = contour(P0) & (dG > BF_TOL)
                    # off-contour pixels of the uncleaned mask that lie on removed components or filled holes,
                    # or next to them (the contour pixel of a hole lies outside the hole)
                    near = cv2.dilate(changed.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                    out[key] = (b["bf"], b["bf_p"], b["bf_r"], float((off0 & near).sum()), float(off0.sum()))
                else:
                    out[key] = (b["tiou5"],)
    return out


def ci(d, rng, b=2000):
    idx = rng.integers(0, len(d), size=(b, len(d)))
    boot = d[idx].mean(1)
    return [float(d.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--table", nargs="*", default=[])
    args = ap.parse_args()
    res = {}
    for ds in BENCH:
        scores = pipeline.load_scores("samba", ds, "mask_zoom")
        with Pool(args.workers) as pool:
            R = [r for r in pool.map(partial(_image, ds=ds, scores=scores), data.list_ids(ds), chunksize=16) if r]
        rng = np.random.default_rng(0)
        o = {"n": len(R)}
        for s in SIZES:
            v = {}
            for name in ("sod", "sam"):
                bf = np.array([r[(name, "bf", s)] for r in R])
                ti = np.array([r[(name, "tiou5", s)][0] for r in R])
                v[name] = {"bf": bf[:, 0], "bf_p": bf[:, 1], "bf_r": bf[:, 2], "tiou5": ti,
                           "off_share": float(bf[:, 3].sum() / max(bf[:, 4].sum(), 1))}
            o[str(s)] = {name: {m: float(v[name][m].mean()) for m in MEAS} | {"off_share": v[name]["off_share"]}
                         for name in v}
            o[str(s)]["diff"] = {m: ci(v["sam"][m] - v["sod"][m], rng) for m in MEAS}
        res[ds] = o
        z = o["0.0"]
        print(f"{ds:9s} n={o['n']} uncleaned: Samba tIoU {z['sod']['tiou5']:.3f} BF {z['sod']['bf']:.3f} | SAM tIoU "
              f"{z['sam']['tiou5']:.3f} BF {z['sam']['bf']:.3f} BF-P {z['sam']['bf_p']:.3f} vs {z['sod']['bf_p']:.3f}",
              flush=True)
        for s in SIZES[1:]:
            c = o[str(s)]
            print(f"   s={s:<6} Samba BF {c['sod']['bf']:.3f} (off on cleaned {c['sod']['off_share']:.2f}) | SAM BF "
                  f"{c['sam']['bf']:.3f} (off on cleaned {c['sam']['off_share']:.2f}) | SAM-Samba BF "
                  f"{c['diff']['bf'][0]:+.3f} [{c['diff']['bf'][1]:+.3f},{c['diff']['bf'][2]:+.3f}] BF-P "
                  f"{c['diff']['bf_p'][0]:+.3f} tIoU {c['diff']['tiou5'][0]:+.3f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fragments_samba.json").write_text(json.dumps(res, indent=1))
    print("wrote", OUT / "fragments_samba.json")
    for p in args.table:
        table(res, Path(p))


def table(res, path):
    def d(c):
        s = f"{c[0]:+.3f}".replace("0.", ".").replace("-", "$-$")
        if s in ("+.000", "$-$.000"):
            s = ".000"
        return s + ("$^{*}$" if c[1] > 0 or c[2] < 0 else "")
    hdr = ["DUTS-TE", "ECSSD", "OMRON", "PASCAL", "HKU-IS"]
    L = [r"\begin{table*}[t]",
         r"\caption{Do small fragments and holes cause SAM's lower boundary F? SAM's mean probability map minus the "
         r"Samba map, both at the tuned thresholds of Table~\ref{m-tab:outline} of the paper, after removing from "
         r"each mask the connected components smaller than the given share of the image and filling the holes "
         r"smaller than it (0: the masks of Table~\ref{m-tab:outline}). ``Off pixels on fragments'': the share of "
         r"each mask's contour pixels farther than 3 pixels from the ground-truth contour that lie on or next to a "
         r"removed component or filled hole at that size. $^{*}$: the paired 95\% bootstrap interval over images "
         r"(2000 resamples) excludes zero.}",
         r"\label{tab:suppl_fragments}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}llccccc@{}}", r"\toprule", r"Size & & " + " & ".join(hdr) + r" \\", r"\midrule"]
    for s in SIZES:
        lab = "0" if s == 0 else f"{100 * s:g}\\%"
        rows = [("SAM $-$ Samba, tIoU", lambda o: d(o[str(s)]["diff"]["tiou5"])),
                ("SAM $-$ Samba, BF", lambda o: d(o[str(s)]["diff"]["bf"])),
                ("SAM $-$ Samba, BF precision", lambda o: d(o[str(s)]["diff"]["bf_p"]))]
        if s:
            rows.append(("off pixels on fragments, SAM / Samba",
                         lambda o: f"{100 * o[str(s)]['sam']['off_share']:.0f} / {100 * o[str(s)]['sod']['off_share']:.0f}\\%"))
        for j, (name, f) in enumerate(rows):
            first = rf"\multirow{{{len(rows)}}}{{*}}{{{lab}}}" if j == 0 else ""
            L.append(f"{first} & {name} & " + " & ".join(f(res[ds]) for ds in BENCH) + r" \\")
        if s != SIZES[-1]:
            L.append(r"\midrule")
    L += [r"\botrule", r"\end{tabular}", r"\end{table*}", ""]
    path.write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
