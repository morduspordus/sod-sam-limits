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
        "dec_b4k": [f"dec_b4k_s{s}" for s in range(3)],
        "sam1": ["sam1"]}             # Dec 13c: SAM's frozen single-mask output (the decoders' starting point)
ORDER = ("sam_pmean", "sam1", "dec_oof", "dec_b4k")     # display order of the table
PAIRS = (("oof_minus_b4k", "dec_oof", "dec_b4k"), ("b4k_minus_sam1", "dec_b4k", "sam1"),
         ("oof_minus_sam1", "dec_oof", "sam1"))


def load_records(ds):
    """The p_dec records (Samba map, SAM's maps, decoders) with the frozen single-mask records of p_sam1 merged in
    by image id (review2.py --extra sam1=samba_sam1frozen, the same scoring)."""
    with open(R2 / "p_dec" / f"samba_{ds}.pkl", "rb") as fh:
        recs = [r for r in pickle.load(fh)["records"] if not r["gt_empty"]]
    with open(R2 / "p_sam1" / f"samba_{ds}.pkl", "rb") as fh:
        extra = {r["id"]: r for r in pickle.load(fh)["records"] if not r["gt_empty"]}
    assert set(extra) == {r["id"] for r in recs}, ds
    for r in recs:
        e = extra[r["id"]]["bnd"]
        for t in T:     # the Samba map is scored identically in both runs
            assert abs(e["sod"][t]["bf"] - r["bnd"]["sod"][t]["bf"]) < 1e-9, (ds, r["id"], t)
        r["bnd"]["sam1"] = e["sam1"]
    return recs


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
        recs = load_records(ds)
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
            print(f"{ds:9s} {name:9s}: best " + " ".join(f"{m} {f(od['best'][m])}" for m in MEAS)
                  + f" | sweep tIoU {od['sweep']['tiou5']}/11 BF {od['sweep']['bf']}/11"
                  + f" | same (n={len(sel)}) " + " ".join(f"{m} {f(od['same'][m])}" for m in MEAS)
                  + f" | thr {od['thr']['tiou5']} {od['thr']['bf']}", flush=True)
        for pk, a, b in PAIRS:       # maps against each other, paired
            o[pk] = {part: {m: ci(at_best(sub, MAPS[a], m, recs) - at_best(sub, MAPS[b], m, recs), rng)
                            for m in ("tiou5", "bf")} for part, sub in (("best", recs), ("same", sel))}
            p = o[pk]
            print(f"{ds:9s} {pk}: best tIoU {f(p['best']['tiou5'])} BF {f(p['best']['bf'])}"
                  f" | same tIoU {f(p['same']['tiou5'])} BF {f(p['same']['bf'])}", flush=True)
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
             "sam1": "Frozen SAM, single-mask output",
             "dec_oof": "Decoder trained on DUTS-TR (out-of-fold maps)",
             "dec_b4k": "Decoder trained on MSRA-B4K (released maps)"}
    L = [r"\begin{table*}[t]",
         r"\caption{The outline of SAM-based maps beyond one threshold (Sect.~\ref{m-sec:outline} of the paper): each "
         r"map minus the Samba map, and in the last rows maps against each other. The frozen single-mask output is what the fine-tuned decoders start from (SAM's single-mask output, the paper's prompt). For a decoder, the per-image score is the mean of the scores of its three training "
         r"runs. ``Best threshold'': each map (each decoder run) binarized at the one threshold per benchmark, among the "
         r"11 levels below, that maximizes the mean measure on the benchmark itself (BF precision and recall at the BF "
         r"threshold), since the decoders have no maps on our tuning images. A free threshold helps a soft map, such as "
         r"SAM's, more than the nearly binary Samba map. ``Same object'': the same measures at the same thresholds, on "
         r"the images where all five maps (the Samba map, SAM's mean map and single-mask output, and both decoders) have IoU $\geq .90$ with "
         r"the ground truth, each map binarized for this test at its one threshold per benchmark of best mean IoU, one "
         r"common subset per benchmark (number of images in the header). ``Wins'': at how many of the 11 common "
         r"thresholds (32, 64, 96, 128, 160, 192, 208, 221, 232, 243, and 250 of 255, every decoder run at the same "
         r"threshold) the map is better on average, point estimates without intervals. $^{*}$: the paired 95\% "
         r"bootstrap interval over images excludes zero.}",
         r"\label{tab:suppl_dec_outline2}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2pt}",
         r"\renewcommand{\arraystretch}{0.92}",
         r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
         r"Map & & " + " & ".join(BENCH) + r" \\",
         r" & same-object images & " + " & ".join(str(out[ds]["same_n"]) for ds in BENCH) + r" \\", r"\midrule"]
    rows = [("best thr., tIoU", lambda o: c(o["best"]["tiou5"])),
            ("best thr., BF", lambda o: c(o["best"]["bf"])),
            ("best thr., BF-P", lambda o: c(o["best"]["bf_p"])),
            ("same object, tIoU", lambda o: c(o["same"]["tiou5"])),
            ("same object, BF", lambda o: c(o["same"]["bf"])),
            ("wins of 11, tIoU / BF", lambda o: f"{o['sweep']['tiou5']} / {o['sweep']['bf']}")]
    for i, name in enumerate(ORDER):
        for j, (lab, f) in enumerate(rows):
            first = rf"\multirow{{{len(rows)}}}{{*}}{{\parbox{{2.6cm}}{{{names[name]}}}}}" if j == 0 else ""
            L.append(f"{first} & {lab} & " + " & ".join(f(out[ds][name]) for ds in BENCH) + r" \\")
        L.append(r"\midrule")
    prow = [("best thr., tIoU", "best", "tiou5"), ("best thr., BF", "best", "bf"),
            ("same object, tIoU", "same", "tiou5"), ("same object, BF", "same", "bf")]
    pname = {"oof_minus_b4k": "DUTS-TR decoder minus MSRA-B4K decoder",
             "b4k_minus_sam1": "MSRA-B4K decoder minus frozen single mask",
             "oof_minus_sam1": "DUTS-TR decoder minus frozen single mask"}
    for i, (pk, _, _) in enumerate(PAIRS):
        for j, (lab, part, m) in enumerate(prow):
            first = (rf"\multirow{{4}}{{*}}{{\parbox{{2.6cm}}{{{pname[pk]}}}}}" if j == 0 else "")
            L.append(f"{first} & {lab} & " + " & ".join(c(out[ds][pk][part][m]) for ds in BENCH) + r" \\")
        if i < len(PAIRS) - 1:
            L.append(r"\midrule")
    L += [r"\botrule", r"\end{tabular}", r"\end{table*}", ""]
    path.write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
