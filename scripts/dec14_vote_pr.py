"""Dec 14 (CVIU review M1): what the tuned vote changes relative to the Samba mask at its F^max threshold.

F^max already gives the Samba map its best global threshold t* per benchmark, so the vote's gain cannot be a uniformly
raised threshold. Per benchmark, for the SOD map binarized at t* (the threshold of the best dataset-mean F, beta^2 =
0.3), at one half (127/255, the paper's mask) and for the saved vote maps (output/<sod>/<ds>/gc_zoom, binary):

  mean per-image precision and recall (images with a non-empty ground truth, as in the F curve), dataset-mean F at
  beta^2 = 0.3 and 1, the paired differences vote - map@t* with 95% bootstrap intervals (2000 resamples, rng 0), and
  the pixels the vote adds to / removes from the mask at t* (percent of that mask's area, summed over images).

Checks: the F of the map at t* must equal the benchmark F^max of the map, and the vote's F the vote's F^max.

  python -I scripts/dec14_vote_pr.py [--sod-model samba] [--workers 12]
"""
import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

from sodsam import data, metrics

BENCH = ("DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS")
OUT = Path(__file__).resolve().parents[1] / "results" / "dec14"


def _levels(pred):
    """The 0..255 levels that f_curve thresholds (min-max normalized, as metrics.f_curve)."""
    return (metrics._minmax(pred) * 255).astype(np.uint8)


def _pr(mask, gt):
    tp = np.count_nonzero(mask & gt)
    n = np.count_nonzero(mask)
    return tp / max(n, 1), tp / max(np.count_nonzero(gt), 1)


def _image(id_, sod, ds):
    g = data.load_gt(ds, id_)
    s = data.read_png(data.run_dir(sod, ds, "sod") / f"{id_}.png")
    v = data.read_png(data.run_dir(sod, ds, "gc_zoom") / f"{id_}.png")
    for name, m in (("sod", s), ("vote", v)):
        if m.shape != g.shape:
            raise ValueError(f"{ds} {id_}: {name} map {m.shape} vs gt {g.shape}")
    x = _levels(s)
    # per-threshold true positives and mask sizes of the SOD map, index 0 = threshold 255 (as f_curve)
    tp = np.bincount(x[g], minlength=256)[::-1].cumsum()
    n = tp + np.bincount(x[~g], minlength=256)[::-1].cumsum()
    return {"gt": int(np.count_nonzero(g)), "tp": tp, "n": n, "curve": metrics.f_curve(s, g),
            "vcurve": metrics.f_curve(v, g), "x": None, "vote": _pr(v > 127, g),
            "vote_n": int(np.count_nonzero(v > 127)), "hist_in_vote": np.bincount(x[v > 127], minlength=256)[::-1].cumsum()}


def f_of(p, r, beta2):
    num = (1 + beta2) * p * r
    return num / np.where(num == 0, 1, beta2 * p + r)


def ci(d, rng, b=2000):
    idx = rng.integers(0, len(d), size=(b, len(d)))
    boot = d[idx].mean(1)
    return [float(d.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", default="samba")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--table", nargs="*", default=[], help="paths of the LaTeX table to write")
    args = ap.parse_args()
    out = {}
    for ds in BENCH:
        ids = data.list_ids(ds)
        with Pool(args.workers) as pool:
            R = pool.map(partial(_image, sod=args.sod_model, ds=ds), ids, chunksize=32)
        R = [r for r in R if r["gt"] > 0]                      # as the F curve: empty ground truths are left out
        gt = np.array([r["gt"] for r in R], float)
        tp = np.stack([r["tp"] for r in R]).astype(float)       # images x 256
        n = np.stack([r["n"] for r in R]).astype(float)
        P = tp / np.where(n == 0, 1, n)
        Rc = tp / gt[:, None]
        mean_curve = np.mean([r["curve"] for r in R], axis=0)
        i_star = int(mean_curve.argmax())                       # index 0 = threshold 255
        t_star = 255 - i_star
        i_half = 255 - 127
        fmax_sod = float(mean_curve.max())
        fmax_vote = float(np.mean([r["vcurve"] for r in R], axis=0).max())
        vp = np.array([r["vote"][0] for r in R])
        vr = np.array([r["vote"][1] for r in R])
        rng = np.random.default_rng(0)
        o = {"n_images": len(R), "t_star": t_star, "fmax_sod": fmax_sod, "fmax_vote": fmax_vote}
        for name, p, r in (("sod_tstar", P[:, i_star], Rc[:, i_star]), ("sod_half", P[:, i_half], Rc[:, i_half]),
                           ("vote", vp, vr)):
            o[name] = {"precision": float(p.mean()), "recall": float(r.mean()),
                       "F03": float(f_of(p, r, 0.3).mean()), "F1": float(f_of(p, r, 1.0).mean())}
        # checks: the map at t* reproduces its F^max; the vote's per-image F reproduces its F^max (binary map)
        assert abs(o["sod_tstar"]["F03"] - fmax_sod) < 1e-9, (ds, o["sod_tstar"]["F03"], fmax_sod)
        assert abs(o["vote"]["F03"] - fmax_vote) < 1e-6, (ds, o["vote"]["F03"], fmax_vote)
        for ref, i in (("tstar", i_star), ("half", i_half)):
            o[f"vote_minus_{ref}"] = {"precision": ci(vp - P[:, i], rng), "recall": ci(vr - Rc[:, i], rng),
                                      "F03": ci(f_of(vp, vr, 0.3) - f_of(P[:, i], Rc[:, i], 0.3), rng),
                                      "F1": ci(f_of(vp, vr, 1.0) - f_of(P[:, i], Rc[:, i], 1.0), rng)}
            # pixels: vote & mask = SOD levels >= threshold inside the vote
            inter = float(sum(r["hist_in_vote"][i] for r in R))
            mask = float(n[:, i].sum())
            vote = float(sum(r["vote_n"] for r in R))
            o[f"pixels_{ref}"] = {"added_pct": 100 * (vote - inter) / mask, "removed_pct": 100 * (mask - inter) / mask}
        out[ds] = o
        d = o["vote_minus_tstar"]
        print(f"{ds:9s} t*={t_star} Fmax sod {fmax_sod:.4f} vote {fmax_vote:.4f} | P/R sod@t* "
              f"{o['sod_tstar']['precision']:.4f}/{o['sod_tstar']['recall']:.4f} sod@1/2 "
              f"{o['sod_half']['precision']:.4f}/{o['sod_half']['recall']:.4f} vote "
              f"{o['vote']['precision']:.4f}/{o['vote']['recall']:.4f} | vote-sod@t* dP {d['precision'][0]:+.4f} "
              f"[{d['precision'][1]:+.4f},{d['precision'][2]:+.4f}] dR {d['recall'][0]:+.4f} "
              f"[{d['recall'][1]:+.4f},{d['recall'][2]:+.4f}] dF1 {d['F1'][0]:+.4f} | pixels vs t*: "
              f"+{o['pixels_tstar']['added_pct']:.1f}% -{o['pixels_tstar']['removed_pct']:.1f}% | vs 1/2: "
              f"+{o['pixels_half']['added_pct']:.2f}% -{o['pixels_half']['removed_pct']:.1f}%", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"vote_pr_{args.sod_model}.json").write_text(json.dumps(out, indent=1))
    print("wrote", OUT / f"vote_pr_{args.sod_model}.json")
    for path in args.table:
        table(out, Path(path))


def table(out, path):
    """Supplementary table (Samba): the vote against the Samba map at its F^max threshold."""
    def f(x):
        return f"{x:.3f}".replace("0.", ".", 1)

    def d(c):
        s = f"{c[0]:+.3f}".replace("0.", ".").replace("-", "$-$")
        return s + ("$^{*}$" if c[1] > 0 or c[2] < 0 else "")
    hdr = ["DUTS-TE", "ECSSD", "OMRON", "PASCAL", "HKU-IS"]
    rows = [(r"Best threshold $t^*$ of the Samba map (of 255)", lambda o: str(o["t_star"])),
            (r"Samba map at $t^*$, precision / recall",
             lambda o: f(o["sod_tstar"]["precision"]) + " / " + f(o["sod_tstar"]["recall"])),
            (r"Samba map at one half, precision / recall",
             lambda o: f(o["sod_half"]["precision"]) + " / " + f(o["sod_half"]["recall"])),
            (r"Tuned vote, precision / recall", lambda o: f(o["vote"]["precision"]) + " / " + f(o["vote"]["recall"])),
            (r"Vote $-$ map at $t^*$, precision", lambda o: d(o["vote_minus_tstar"]["precision"])),
            (r"Vote $-$ map at $t^*$, recall", lambda o: d(o["vote_minus_tstar"]["recall"])),
            (r"Vote adds / removes (\% of the mask at $t^*$)",
             lambda o: f"{o['pixels_tstar']['added_pct']:.1f} / {o['pixels_tstar']['removed_pct']:.1f}"),
            (r"Vote adds / removes (\% of the mask at one half)",
             lambda o: f"{o['pixels_half']['added_pct']:.1f} / {o['pixels_half']['removed_pct']:.1f}")]
    L = [r"\begin{table*}[t]",
         r"\caption{The tuned vote for Samba against the Samba map at its own best threshold (Sect.~\ref{m-sec:gain} of "
         r"the paper). $\Fmax$ gives the Samba map the threshold $t^*$ of its best dataset-mean $F$ on each benchmark, so "
         r"the vote's gain in $\Fmax$ is a gain over the mask at $t^*$, not over the mask at one half. Precision and "
         r"recall are means over the images with a non-empty ground truth (PASCAL-S's images with an empty ground truth "
         r"are left out here). $^{*}$: the paired 95\% bootstrap interval over images (2000 resamples) excludes zero. "
         r"Pixels are summed over the images of a benchmark.}",
         r"\label{tab:suppl_vote_pr}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}lccccc@{}}", r"\toprule", " & " + " & ".join(hdr) + r" \\", r"\midrule"]
    for lab, fn in rows:
        L.append(lab + " & " + " & ".join(fn(out[ds]) for ds in BENCH) + r" \\")
    L += [r"\botrule", r"\end{tabular}", r"\end{table*}", ""]
    path.write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
