"""Dec 13c reviews (TPAMI W1): why SAM's frozen mean map minus the Samba map on right-object images differs between
Table S-outline-sameobj (S53: thresholds chosen on the tuning images, subset = both masks IoU >= .90 at their tuned
trimap-IoU thresholds) and Table S-dec-outline2 (S23: thresholds best on the benchmark, subset = all five maps of S23
IoU >= .90 at their benchmark-best IoU thresholds). Each subset under each threshold protocol, from the review2
records of results/review2/p_dec (the 11 stored levels contain the tuned thresholds of report_samba.json).

  python -I scripts/dec13c_sameobj_protocol.py
"""
import json
import sys
import pickle
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dec13_dec_outline import load_records

R2 = Path(__file__).resolve().parents[1] / "results" / "review2"
BENCH = ("DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS")
T = (32, 64, 96, 128, 160, 192, 208, 221, 232, 243, 250)
KEYS = ["sod", "sam_pmean"] + [f"dec_{d}_s{s}" for d in ("oof", "b4k") for s in range(3)] + ["sam1"]
# the right-object subset of Table S-dec-outline2: all five maps there (sam1, the frozen single mask, since Dec 13c)
GROUPS = {"sod": ["sod"], "sam_pmean": ["sam_pmean"], "dec_oof": KEYS[2:5], "dec_b4k": KEYS[5:8], "sam1": ["sam1"]}
MEAS = ("tiou5", "bf", "iou")


def ci(d, rng, b=2000):
    idx = rng.integers(0, len(d), size=(b, len(d)))
    boot = d[idx].mean(1)
    return [float(d.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def main():
    tun = json.loads((R2 / "report_samba.json").read_text())["thr_tuned"]
    out = {}
    for ds in BENCH:
        recs = load_records(ds)
        A = {(k, t, m): np.array([r["bnd"][k][t][m] for r in recs]) for k in KEYS for t in T for m in MEAS}
        best = {(k, m): max(T, key=lambda t: A[(k, t, m)].mean()) for k in KEYS for m in MEAS}
        def score(g, m, thr):         # per image, the group's mean over its keys
            if thr == "tuned":
                return A[(g, tun[g][m], m)]
            return np.mean([A[(k, best[(k, m)], m)] for k in GROUPS[g]], axis=0)
        s23 = np.ones(len(recs), bool)
        for g in GROUPS:
            s23 &= score(g, "iou", "best") >= 0.9
        s53 = (A[("sod", tun["sod"]["tiou5"], "iou")] >= 0.9) & (A[("sam_pmean", tun["sam_pmean"]["tiou5"], "iou")] >= 0.9)
        rng = np.random.default_rng(0)
        o = {"n_s53": int(s53.sum()), "n_s23": int(s23.sum()), "n_both": int((s53 & s23).sum())}
        for sname, sub in (("all", np.ones(len(recs), bool)), ("s53", s53), ("s23", s23)):
            for thr in ("tuned", "best"):
                for m in ("bf", "tiou5"):
                    d = (score("sam_pmean", m, thr) - score("sod", m, thr))[sub]
                    o[f"{sname}/{thr}/{m}"] = ci(d, rng)
        o["thr"] = {"tuned": {g: tun[g] for g in ("sod", "sam_pmean")},
                    "best": {k: {m: best[(k, m)] for m in MEAS} for k in ("sod", "sam_pmean")}}
        out[ds] = o
        f = lambda v: f"{v[0]:+.3f}{'*' if v[1] > 0 or v[2] < 0 else ' '}"
        print(f"{ds:9s} n S53 {o['n_s53']} S23 {o['n_s23']} both {o['n_both']} | thr best sod {o['thr']['best']['sod']} "
              f"sam {o['thr']['best']['sam_pmean']}", flush=True)
        for sname in ("all", "s53", "s23"):
            print("   " + sname.ljust(4) + " ".join(f"{thr}/{m} {f(o[f'{sname}/{thr}/{m}'])}"
                                                for thr in ("tuned", "best") for m in ("bf", "tiou5")), flush=True)
    (R2 / "dec13c_sameobj_protocol.json").write_text(json.dumps(out, indent=1))
    print("wrote", R2 / "dec13c_sameobj_protocol.json")
    if len(sys.argv) > 2 and sys.argv[1] == "--table":
        table(out, Path(sys.argv[2]))


def table(out, path):
    def c(v):
        s = f"{v[0]:+.3f}".replace("0.", ".").replace("-", "$-$")
        if abs(v[0]) < 0.0005:
            s = ".000"
        return s + ("$^{*}$" if v[1] > 0 or v[2] < 0 else "")
    subs = [("all", "all images"), ("s53", r"right object, Table~\ref{tab:suppl_outline_sameobj}"),
            ("s23", r"right object, Table~\ref{tab:suppl_dec_outline2}")]
    thrs = [("tuned", "tuning images"), ("best", "benchmark")]
    L = [r"\begin{table}[t]",
         r"\caption{SAM's frozen mean probability map minus the Samba map on the right-object images under the two "
         r"protocols of Tables~\ref{tab:suppl_outline_sameobj} and~\ref{tab:suppl_dec_outline2}. Subsets: all images, "
         r"the images where both maps have IoU $\geq .90$ with the ground truth at their thresholds of best trimap IoU "
         r"on the tuning images (Table~\ref{tab:suppl_outline_sameobj}), and the images where SAM's mean map, the Samba "
         r"map, SAM's single-mask output, and both fine-tuned decoders have IoU $\geq .90$ at their thresholds of best "
         r"IoU on the benchmark "
         r"(Table~\ref{tab:suppl_dec_outline2}). Thresholds of the measures: chosen per measure on the tuning images "
         r"(as in Table~\ref{m-tab:outline} of the paper) or on the benchmark itself. $^{*}$: the paired 95\% bootstrap "
         r"interval over images excludes zero.}",
         r"\label{tab:suppl_sameobj_protocol}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2pt}",
         r"\begin{tabular}{@{}lllccccc@{}}", r"\toprule",
         r"Images & Thresholds & & " + " & ".join(BENCH) + r" \\", r"\midrule"]
    for i, (sk, sl) in enumerate(subs):
        n = "" if sk == "all" else " (" + ", ".join(str(out[d][f"n_{sk}"]) for d in BENCH) + ")"
        for j, (tk, tl) in enumerate(thrs):
            for k, (m, ml) in enumerate((("bf", "BF"), ("tiou5", "tIoU"))):
                first = rf"\multirow{{4}}{{*}}{{\parbox{{2.4cm}}{{{sl}}}}}" if j == 0 and k == 0 else ""
                tcell = tl if k == 0 else ""
                L.append(f"{first} & {tcell} & {ml} & " + " & ".join(c(out[d][f'{sk}/{tk}/{m}']) for d in BENCH) + r" \\")
        if i < len(subs) - 1:
            L.append(r"\midrule")
    L += [r"\botrule", r"\end{tabular}", r"\end{table}", ""]
    path.write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
