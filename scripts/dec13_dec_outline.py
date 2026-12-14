"""Dec 13 reviews (IJCV W1, then dec13b TPAMI W2 / IJCV W1): the outline of SAM-based maps against the Samba map beyond
one threshold. Maps: SAM's frozen mean probability map (sam_pmean, the map of Table 6), the decoder fine-tuned on
DUTS-TR with out-of-fold maps (dec_oof) and the decoder fine-tuned on MSRA-B4K with the released Samba's maps (dec_b4k).

From the review2 records (results/review2/p_dec/samba_<ds>.pkl, keys sod, sam_pmean, dec_<name>_s<run>), per benchmark,
each map minus the Samba map (paired over the images with a non-empty ground truth, 95% intervals over 2000 resamples,
rng 0):

  best     each map at its own best threshold for the measure on the benchmark itself (the threshold among the 11 of
           review2.py that maximizes the mean measure; BF precision and recall at the BF threshold). The decoders have
           no maps on our tuning images, so this replaces the tuned thresholds of Table 6 and favours every map alike.
           For a decoder, the per-image score is the mean of its three runs' scores (each run at its own best
           threshold), not the score of an averaged map.
  sweep    at how many of the 11 common thresholds the map (run mean) beats the Samba map on average (tIoU and BF)
  same     the measures as in "best", on ONE common subset per benchmark: the images where every map (the Samba map,
           SAM's mean map and both decoders, a decoder by its run mean) has region IoU >= 0.90 with the ground truth,
           each binarized at its own threshold of best mean region IoU. All rows are paired over the same images.

  python -I scripts/dec13_dec_outline.py [--table <path>]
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
MAPS = {"sam_pmean": ["sam_pmean"],
        "dec_oof": [f"dec_oof_s{s}" for s in range(3)],
        "dec_b4k": [f"dec_b4k_s{s}" for s in range(3)]}


def ci(d, rng, b=2000):
    idx = rng.integers(0, len(d), size=(b, len(d)))
    boot = d[idx].mean(1)
    return {"mean": float(d.mean()), "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def arr(recs, key, t, meas):
    return np.array([r["bnd"][key][t][meas] for r in recs])


def best_t(recs, key, meas):
    m = "bf" if meas in ("bf_p", "bf_r") else meas
    return max(T, key=lambda t: arr(recs, key, t, m).mean())


def at_best(recs, keys, meas, thr_from):
    """Per-image score, the mean over keys, each key at its best threshold for meas on thr_from (the full benchmark)."""
    return np.mean([arr(recs, k, best_t(thr_from, k, meas), meas) for k in keys], axis=0)


def main():
    out = {}
    for ds in BENCH:
        with open(R2 / "p_dec" / f"samba_{ds}.pkl", "rb") as fh:
            recs = [r for r in pickle.load(fh)["records"] if not r["gt_empty"]]
        rng = np.random.default_rng(0)
        o = {"n": len(recs)}
        # the common same-object subset
        good = np.ones(len(recs), bool)
        for keys in [["sod"]] + list(MAPS.values()):
            good &= at_best(recs, keys, "iou", recs) >= 0.9
        sel = [r for r, g in zip(recs, good) if g]
        o["same_n"] = len(sel)
        for name, keys in MAPS.items():
            od = {"best": {}, "sweep": {}, "same": {}, "thr": {}}
            for meas in MEAS:
                sod = at_best(recs, ["sod"], meas, recs)
                od["best"][meas] = ci(at_best(recs, keys, meas, recs) - sod, rng)
                od["thr"][meas] = {"sod": best_t(recs, "sod", meas), "map": [best_t(recs, k, meas) for k in keys]}
            for meas in ("tiou5", "bf"):
                od["sweep"][meas] = sum(int(np.mean([arr(recs, k, t, meas) for k in keys], axis=0).mean()
                                            > arr(recs, "sod", t, meas).mean()) for t in T)
            for meas in MEAS:     # thresholds from the full benchmark, scores on the subset
                od["same"][meas] = ci(at_best(sel, keys, meas, recs) - at_best(sel, ["sod"], meas, recs), rng)
            o[name] = od
            f = lambda c: f"{c['mean']:+.4f}{'*' if c['ci'][0] > 0 or c['ci'][1] < 0 else ' '}"
            if name == "dec_b4k":    # the two decoders against each other, paired
                o["oof_minus_b4k"] = {
                    part: {m: ci(at_best(sub, MAPS["dec_oof"], m, recs) - at_best(sub, MAPS["dec_b4k"], m, recs), rng)
                           for m in ("tiou5", "bf")} for part, sub in (("best", recs), ("same", sel))}
                p = o["oof_minus_b4k"]
                print(f"{ds:9s} DUTS-TR minus MSRA-B4K decoder: best tIoU {f(p['best']['tiou5'])} BF {f(p['best']['bf'])}"
                      f" | same tIoU {f(p['same']['tiou5'])} BF {f(p['same']['bf'])}", flush=True)
            print(f"{ds:9s} {name:9s}: best " + " ".join(f"{m} {f(od['best'][m])}" for m in MEAS)
                  + f" | sweep tIoU {od['sweep']['tiou5']}/11 BF {od['sweep']['bf']}/11"
                  + f" | same (n={len(sel)}) " + " ".join(f"{m} {f(od['same'][m])}" for m in MEAS)
                  + f" | thr {od['thr']['tiou5']} {od['thr']['bf']}", flush=True)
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
    names = {"sam_pmean": "Frozen SAM, mean probability map",
             "dec_oof": "Decoder trained on DUTS-TR (out-of-fold maps)",
             "dec_b4k": "Decoder trained on MSRA-B4K (released maps)"}
    L = [r"\begin{table*}[t]",
         r"\caption{The outline of SAM-based maps beyond one threshold (Sect.~\ref{m-sec:outline} of the paper): each "
         r"map minus the Samba map, and in the last rows the two decoders against each other. For a decoder, the per-image score is the mean of the scores of its three training "
         r"runs. ``Best threshold'': each map (each decoder run) binarized at the one threshold per benchmark, among the "
         r"11 levels below, that maximizes the mean measure on the benchmark itself (BF precision and recall at the BF "
         r"threshold), since the decoders have no maps on our tuning images. A free threshold helps a soft map, such as "
         r"SAM's, more than the nearly binary Samba map. ``Same object'': the same measures at the same thresholds, on "
         r"the images where all four maps (the Samba map, SAM's mean map, and both decoders) have IoU $\geq .90$ with "
         r"the ground truth, each map binarized for this test at its one threshold per benchmark of best mean IoU, one "
         r"common subset per benchmark (number of images in the header). ``Wins'': at how many of the 11 common "
         r"thresholds (32, 64, 96, 128, 160, 192, 208, 221, 232, 243, and 250 of 255, every decoder run at the same "
         r"threshold) the map is better on average, point estimates without intervals. $^{*}$: the paired 95\% "
         r"bootstrap interval over images excludes zero.}",
         r"\label{tab:suppl_dec_outline2}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2pt}",
         r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
         r"Map & & " + " & ".join(BENCH) + r" \\",
         r" & same-object images & " + " & ".join(str(out[ds]["same_n"]) for ds in BENCH) + r" \\", r"\midrule"]
    rows = [("best thr., tIoU", lambda o: c(o["best"]["tiou5"])),
            ("best thr., BF", lambda o: c(o["best"]["bf"])),
            ("best thr., BF-P", lambda o: c(o["best"]["bf_p"])),
            ("best thr., BF-R", lambda o: c(o["best"]["bf_r"])),
            ("same object, tIoU", lambda o: c(o["same"]["tiou5"])),
            ("same object, BF", lambda o: c(o["same"]["bf"])),
            ("wins of 11, tIoU / BF", lambda o: f"{o['sweep']['tiou5']} / {o['sweep']['bf']}")]
    for i, name in enumerate(MAPS):
        for j, (lab, f) in enumerate(rows):
            first = rf"\multirow{{7}}{{*}}{{\parbox{{2.6cm}}{{{names[name]}}}}}" if j == 0 else ""
            L.append(f"{first} & {lab} & " + " & ".join(f(out[ds][name]) for ds in BENCH) + r" \\")
        L.append(r"\midrule")
    prow = [("best thr., tIoU", "best", "tiou5"), ("best thr., BF", "best", "bf"),
            ("same object, tIoU", "same", "tiou5"), ("same object, BF", "same", "bf")]
    for j, (lab, part, m) in enumerate(prow):
        first = (r"\multirow{4}{*}{\parbox{2.6cm}{DUTS-TR decoder minus MSRA-B4K decoder}}" if j == 0 else "")
        L.append(f"{first} & {lab} & " + " & ".join(c(out[ds]["oof_minus_b4k"][part][m]) for ds in BENCH) + r" \\")
    L += [r"\botrule", r"\end{tabular}", r"\end{table*}", ""]
    path.write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
