"""Dec 13 reviews (IJCV W1): is the fine-tuned decoder's better outline more than a recall gain at one threshold?

From the review2 records with the decoders' maps (results/review2/p_dec/samba_<ds>.pkl, keys dec_<name>_s<run>), per
benchmark, the decoder's map minus the Samba map (paired over the images with a non-empty ground truth, 95% intervals
over 2000 resamples, rng 0):

  best     each map at its own best threshold for the measure on the benchmark itself (the threshold among the 11 of
           review2.py that maximizes the mean measure; BF precision and recall at the BF threshold). The decoders have
           no maps on our tuning images, so this replaces the tuned thresholds of Table 6. It favours both maps
           alike. Per image, the decoder's score is the mean over its three runs (each run at its own best threshold).
  sweep    the number of the 11 common thresholds at which the run-mean decoder beats the Samba map (mean difference
           > 0) in tIoU and in BF
  same     both at one half, on the images where both masks have region IoU >= 0.90 with the ground truth (the same,
           correct object, as Table S-outline-sameobj)

  python -I scripts/dec13_dec_outline.py
"""
import json
import sys
import pickle
from pathlib import Path

import numpy as np

R2 = Path(__file__).resolve().parents[1] / "results" / "review2"
BENCH = ("DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS")
T = (32, 64, 96, 128, 160, 192, 208, 221, 232, 243, 250)
MEAS = ("tiou5", "bf", "bf_p", "bf_r")
DECS = ("dec_oof", "dec_b4k")


def ci(d, rng, b=2000):
    idx = rng.integers(0, len(d), size=(b, len(d)))
    boot = d[idx].mean(1)
    return {"mean": float(d.mean()), "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def arr(recs, key, t, meas):
    return np.array([r["bnd"][key][t][meas] for r in recs])


def best_t(recs, key, meas):
    m = "bf" if meas in ("bf_p", "bf_r") else meas
    return max(T, key=lambda t: arr(recs, key, t, m).mean())


def main():
    out = {}
    for ds in BENCH:
        with open(R2 / "p_dec" / f"samba_{ds}.pkl", "rb") as fh:
            recs = [r for r in pickle.load(fh)["records"] if not r["gt_empty"]]
        rng = np.random.default_rng(0)
        o = {"n": len(recs)}
        for dec in DECS:
            keys = [f"{dec}_s{s}" for s in range(3)]
            od = {"best": {}, "sweep": {}, "same": {}, "thr": {}}
            for meas in MEAS:
                ts = best_t(recs, "sod", meas)
                sod = arr(recs, "sod", ts, meas)
                tk = [best_t(recs, k, meas) for k in keys]
                dv = np.mean([arr(recs, k, t, meas) for k, t in zip(keys, tk)], axis=0)
                od["best"][meas] = ci(dv - sod, rng)
                od["thr"][meas] = {"sod": ts, "dec": tk}
            for meas in ("tiou5", "bf"):
                wins = 0
                for t in T:
                    dv = np.mean([arr(recs, k, t, meas) for k in keys], axis=0)
                    wins += int(dv.mean() > arr(recs, "sod", t, meas).mean())
                od["sweep"][meas] = wins
            sel = [r for r in recs if r["bnd"]["sod"][128]["iou"] >= 0.9
                   and np.mean([r["bnd"][k][128]["iou"] for k in keys]) >= 0.9]
            od["same"]["n"] = len(sel)
            for meas in MEAS:
                dv = np.mean([arr(sel, k, 128, meas) for k in keys], axis=0)
                od["same"][meas] = ci(dv - arr(sel, "sod", 128, meas), rng)
            o[dec] = od
            f = lambda c: f"{c['mean']:+.3f}{'*' if c['ci'][0] > 0 or c['ci'][1] < 0 else ' '}"
            print(f"{ds:9s} {dec}: best " + " ".join(f"{m} {f(od['best'][m])}" for m in MEAS)
                  + f" | sweep tIoU {od['sweep']['tiou5']}/11 BF {od['sweep']['bf']}/11"
                  + f" | same (n={od['same']['n']}) " + " ".join(f"{m} {f(od['same'][m])}" for m in MEAS), flush=True)
        out[ds] = o
    (R2 / "dec13_dec_outline.json").write_text(json.dumps(out, indent=1))
    print("wrote", R2 / "dec13_dec_outline.json")
    if len(sys.argv) > 2 and sys.argv[1] == "--table":
        table(out, Path(sys.argv[2]))


def table(out, path):
    def c(x):
        s = f"{x['mean']:+.3f}".replace("0.", ".").replace("-", "$-$")
        if abs(x["mean"]) < 0.0005:
            s = ".000"
        return s + ("$^{*}$" if x["ci"][0] > 0 or x["ci"][1] < 0 else "")
    names = {"dec_oof": "DUTS-TR, out-of-fold maps", "dec_b4k": "MSRA-B4K, released Samba's maps"}
    L = [r"\begin{table*}[t]",
         r"\caption{The fine-tuned decoder's outline beyond one threshold (Sect.~\ref{m-sec:outline} of the paper): the "
         r"decoder's map minus the Samba map, per image the mean over the decoder's three runs. ``Best threshold'': each "
         r"map at the threshold that maximizes the measure on the benchmark itself (BF precision and recall at the BF "
         r"threshold), since the decoders have no maps on our tuning images. This favours both maps alike. ``Same "
         r"object'': both at one half, on the images where both masks have IoU $\geq .90$ with the ground truth "
         r"(number of images in parentheses). ``Wins'': at how many of 11 common thresholds the decoder is better on "
         r"average. $^{*}$: the paired 95\% bootstrap interval over images excludes zero.}",
         r"\label{tab:suppl_dec_outline2}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2pt}",
         r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
         r"Decoder trained on & & " + " & ".join(BENCH) + r" \\", r"\midrule"]
    for i, dec in enumerate(DECS):
        rows = [("best threshold, tIoU", lambda ds: c(out[ds][dec]["best"]["tiou5"])),
                ("best threshold, BF", lambda ds: c(out[ds][dec]["best"]["bf"])),
                ("best threshold, BF-P", lambda ds: c(out[ds][dec]["best"]["bf_p"])),
                ("best threshold, BF-R", lambda ds: c(out[ds][dec]["best"]["bf_r"])),
                ("same object, tIoU", lambda ds: c(out[ds][dec]["same"]["tiou5"]) + f" ({out[ds][dec]['same']['n']})"),
                ("same object, BF", lambda ds: c(out[ds][dec]["same"]["bf"])),
                ("wins of 11, tIoU / BF", lambda ds: f"{out[ds][dec]['sweep']['tiou5']} / {out[ds][dec]['sweep']['bf']}")]
        for j, (lab, f) in enumerate(rows):
            first = rf"\multirow{{7}}{{*}}{{\parbox{{2.6cm}}{{{names[dec]}}}}}" if j == 0 else ""
            L.append(f"{first} & {lab} & " + " & ".join(f(ds) for ds in BENCH) + r" \\")
        if i < len(DECS) - 1:
            L.append(r"\midrule")
    L += [r"\botrule", r"\end{tabular}", r"\end{table*}", ""]
    path.write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
