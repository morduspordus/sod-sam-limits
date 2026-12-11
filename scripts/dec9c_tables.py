"""Supplementary tables of the round-5 reviews (Dec 9c).

  metrics    results/dec9c/metrics_more.json (metrics_more.py) -> tables/suppl_metrics_more.tex
  hr_native  results/dec9c/hr_native_outline.json (hr_native_outline.py) -> tables/suppl_hr_native.tex
  samft2     results/dec9c/samft2/*.json (finetune_sam_decoder.py runs + bootstrap) -> tables/suppl_samft2.tex
  oof        results/dec9c/oof/*.json (out-of-fold Samba, head + fine-tuned decoder) -> tables/suppl_oof.tex
  tablelin   results/tune2 + eval_*_table_lin_seed1.json (experiment 5) -> printed (the text quotes it)

  python scripts/dec9c_tables.py --paper ../../Papers/VisualComputer2026 --only metrics
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dec9_tables import D9, eval_rows, load, sg as sg9, table  # noqa: E402

RES =Path(__file__).resolve().parents[1] / "results"
DS = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
SHORT = {"DUTS-TE": "DUTS-TE", "ECSSD": "ECSSD", "DUT-OMRON": "OMRON", "PASCAL-S": "PASCAL", "HKU-IS": "HKU-IS"}
NAME = {"samba": "Samba", "selfreformer": "SelfReformer"}


def f3(v):
    s = f"{v:.3f}"
    return s[1:] if v >= 0 and v < 1 else ("$-$" + s[2:] if v < 0 and v > -1 else s)


def sg(v):
    r = round(v, 3)
    if r == 0:
        return ".000"
    return ("+" if r > 0 else "$-$") + f"{abs(r):.3f}"[1:]


def star(ci):
    return r"$^{*}$" if ci[0] > 0 or ci[1] < 0 else ""


def resize(lines):
    return [r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%"] + lines + ["}"]


def metrics_table(paper):
    d = json.loads((RES / "dec9c" / "metrics_more.json").read_text())
    rows_def = [("sod", "SOD map"), ("sam_conf", "SAM, most confident mask"), ("vote", "tuned vote"),
                ("head", "fusion head (mean of 3 seeds)")]
    meas = [("wF", r"weighted $F$-measure $F^{w}_{\beta}$ ($\beta^2 = 1$)"),
            ("F1max", r"$F^{\max}$ with $\beta^2 = 1$"),
            ("BF", r"boundary $F$-measure (3 px) of the mask at one half")]
    body = [r" & DUTS-TE & ECSSD & OMRON & PASCAL & HKU-IS \\", r"\midrule"]
    for mi, (m, title) in enumerate(meas):
        body.append(r"\multicolumn{6}{@{}l}{\emph{" + title + r"}} \\")
        for sod in ("samba", "selfreformer"):
            for k, lab in rows_def:
                cells = []
                for ds in DS:
                    row = d[f"{sod} {ds}"]
                    v = row[k][m]
                    if k in ("vote", "head"):
                        df = row["diff"][f"{k}-sod"][m]
                        cells.append(f"{f3(v)} ({sg(df[0])}{star(df[1:])})")
                    else:
                        cells.append(f3(v))
                body.append(f"{NAME[sod]}, {lab} & " + " & ".join(cells) + r" \\")
            if sod == "samba":
                body.append(r"\addlinespace[2pt]")
        if mi < len(meas) - 1:
            body.append(r"\midrule")
    lines = [r"\begin{table*}[t]",
             r"\caption{The comparisons of Tables~1 and~2 of the paper under measures that do not weigh precision more "
             r"than recall. The weighted $F$-measure~\cite{margolin2014evaluate} (PySODMetrics' implementation, "
             r"threshold-free), $F^{\max}$ with $\beta^2 = 1$, and the boundary $F$-measure of Table~\ref{m-tab:outline} of the paper, "
             r"with every soft map binarized at one half and the vote as it is. In parentheses: the difference from "
             r"the SOD map, computed before rounding; $^{*}$: its paired 95\% bootstrap interval over images "
             r"excludes zero. The head's per-image values are averaged over its three training runs.}",
             r"\label{tab:suppl_metrics_more}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}"]
    lines += resize([r"\begin{tabular}{@{}lccccc@{}}", r"\toprule"] + body + [r"\botrule", r"\end{tabular}"])
    lines += [r"\end{table*}"]
    (paper / "tables" / "suppl_metrics_more.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote suppl_metrics_more.tex")


# ---------------------------------------------------------------- round-5 experiments 1, 2 and 4
D9C = RES / "dec9c"
SETS = DS + ["SOC-Val"]


def _soc(m):
    soc = load(D9 / f"eval_{m}_soc.json")["datasets"]["SOC-Val"]
    return soc["sod"]["Fmax"], [v["Fmax"] for k, v in soc.items() if k.startswith("v2:")][0]


def _diff_cells(bs, key, sets, check=None):
    """Gain cells with intervals; check: the gains computed from the score files (must equal the bootstrap's)."""
    cells = []
    for i, d in enumerate(sets):
        r = bs[f"{key}/{d}"]
        if check is not None:
            assert abs(r["F_diff"] - check[i]) < 1e-6, (key, d, r["F_diff"], check[i])
        st = "$^{*}$" if r["F_ci"][0] > 0 or r["F_ci"][1] < 0 else ""
        cells.append(f"{sg9(r['F_diff'])}{st} {{\\scriptsize [{sg9(r['F_ci'][0])}, {sg9(r['F_ci'][1])}]}}")
    return cells


def _best_epoch(ft):
    """(selected epoch, number of trained epochs) of a finetune_sam_decoder.py log (epoch -1: SAM before training)."""
    log = ft["log"]
    best = max(range(len(log)), key=lambda i: (sum(v["Fmax"] for v in log[i]["val"].values()), -i))
    return log[best]["epoch"] + 1, len(log) - 1


D10S = RES / "dec10" / "seeds"


def _seed_rows(ft0, bs0, tag, sod):
    """Rows for seeds 1 and 2 (jobs/dec10/samft_seeds*.sbatch): the mean Fmax of the three runs and the gain of
    each further run over the SOD map ($^{*}$: its paired bootstrap interval excludes zero)."""
    fts = [ft0] + [load(D10S / f"{tag}_s{s}.json") for s in (1, 2)]
    bss = [bs0] + [load(D10S / f"{tag}_s{s}_boot.json") for s in (1, 2)]
    # the training runs' seeds (an --eval-only result does not record the seed it was trained with)
    assert ft0["args"]["seed"] == 0, tag
    for s in (1, 2):
        tr = load(D10S / f"{tag}_s{s}_train.json")
        assert tr["args"]["seed"] == s and tr["args"]["tag"] == f"{tag}_s{s}", (tag, s)
    f = [[ft["test"][d]["Fmax"] for d in SETS] for ft in fts]
    for b, fs in zip(bss, f):  # the bootstrap gains must equal the score files'
        for i, d in enumerate(SETS):
            assert abs(b[f"x-sod/{d}"]["F_diff"] - (fs[i] - sod[i])) < 1e-6, (tag, d)
    mean = [sum(v[i] for v in f) / 3 for i in range(len(SETS))]
    cells = []
    for i, d in enumerate(SETS):
        cells.append(" / ".join(sg9(b[f"x-sod/{d}"]["F_diff"]) + star(b[f"x-sod/{d}"]["F_ci"]) for b in bss[1:]))
    return [[r"\quad mean of 3 runs"] + [f3(v) for v in mean],
            [r"\quad mean $-$ SOD map"] + [sg(m - s) for m, s in zip(mean, sod)],
            [r"\quad runs 2 / 3 $-$ SOD map"] + cells]


def samft2_table(paper):
    """Experiment 4: the decoder fine-tuned longer at a higher rate, and LoRA on the image encoder (samft2.sbatch)."""
    rows = []
    for m, name in (("samba", "Samba"), ("selfreformer", "SelfReformer")):
        ev = eval_rows(RES / f"eval_{m}_zoom_5300.json")
        s0, v0 = _soc(m)
        sod, vote = ev["sod"] + [s0], ev["vote"] + [v0]
        r4 = load(D9 / f"{m}_samft.json")["test"]
        rows.append([f"{name}, SOD map"] + [f3(v) for v in sod])
        rows.append([f"{name}, tuned vote (paper)"] + [f3(v) for v in vote])
        rows.append([f"{name}, decoder, 8 epochs at $3 \\cdot 10^{{-5}}$"] + [f3(r4[d]["Fmax"]) for d in SETS])
        for tag, lab in (("samft_long", "decoder, 20 epochs at $10^{-4}$"),
                         ("samft_lora", "decoder + LoRA on the encoder")):
            ft = load(D9C / "samft2" / f"{m}_{tag}.json")
            bs = load(D9C / "samft2" / f"{m}_{tag}_boot.json")
            f = [ft["test"][d]["Fmax"] for d in SETS]
            ep, n = _best_epoch(ft)
            rows.append([f"{name}, {lab} (epoch {ep} of {n})"] + [f3(v) for v in f])
            rows.append([r"\quad $-$ SOD map"] + _diff_cells(bs, "x-sod", SETS, [a - b for a, b in zip(f, sod)]))
            if m == "samba" and tag == "samft_lora":
                rows += _seed_rows(ft, bs, "samba_samft_lora", sod)
        if m == "samba":
            rows.append(r"\midrule")
    cap = (r"A stronger adaptation of SAM~2.1 as the refiner ($\Fmax$), with the paper's prompt and the training and "
           r"selection images of Table~\ref{tab:suppl_samft}. The decoder is fine-tuned for 20 epochs at a learning "
           r"rate of $10^{-4}$ instead of 8 epochs at $3 \cdot 10^{-5}$, or, in addition, low-rank adapters (LoRA, "
           r"rank 8) on the query, key, and value projections of every attention block of SAM's image encoder are "
           r"trained with it (learning rate $10^{-4}$). The epoch with the highest mean $\Fmax$ on MSOD and MSRA-B1K "
           r"is selected (epoch 0: SAM before training). The long run of Samba reached the time limit of the job "
           r"after 16 of its 20 epochs, 14 epochs past its selected one. Rows ``$-$ SOD map'': gain over the SOD map with its paired 95\% bootstrap interval; "
           r"$^{*}$: the interval excludes zero. For Samba with LoRA, two more training runs with other seeds "
           r"(selected in the same way) give the mean of three runs and the gains of runs 2 and 3.")
    (paper / "tables" / "suppl_samft2.tex").write_text(
        table("tab:suppl_samft2", cap, [""] + [SHORT.get(d, "SOC") for d in SETS], rows,
              "@{}l" + "c" * len(SETS) + "@{}", star=True), encoding="utf-8")
    print("wrote suppl_samft2.tex")


def oof_table(paper):
    """Experiment 1: the head and the fine-tuned decoder trained on out-of-fold Samba maps of DUTS-TR."""
    ev = eval_rows(RES / "eval_samba_zoom_5300.json")
    s0, v0 = _soc("samba")
    sod, vote = ev["sod"] + [s0], ev["vote"] + [v0]
    heads = lambda pre: [load(RES / "heads" / f"{pre}{s}.json")["test"] for s in ("", "_s1", "_s2")]
    b4k, dtr = heads("samba_hz"), heads("samba_hz_dutstr")
    oof = [load(D9C / "oof" / f"samba_hz_oof_s{s}.json")["test"] for s in range(3)]
    mean = lambda hs, d: sum(h[d]["Fmax"] for h in hs) / len(hs)
    soc_b4k = load(D9 / "samba_hz_soc.json")["test"]["SOC-Val"]["Fmax"]
    rows = [["Samba map (released weights)"] + [f3(v) for v in sod],
            ["tuned vote (paper)"] + [f3(v) for v in vote],
            ["head, MSRA-B4K (paper, 3 seeds)"] + [f3(mean(b4k, d)) for d in DS] + [f3(soc_b4k) + r"$^{\dagger}$"],
            ["head, DUTS-TR, released maps (3 seeds)"] + [f3(mean(dtr, d)) for d in DS] + ["--"],
            ["head, DUTS-TR, out-of-fold maps (3 seeds)"] + [f3(mean(oof, d)) for d in SETS]]
    bs = load(D9C / "oof" / "oof_samba_hz_oof_s0_boot.json")
    rows.append([r"\quad first seed $-$ Samba map"]
                + _diff_cells(bs, "x-sod", SETS, [oof[0][d]["Fmax"] - s for d, s in zip(SETS, sod)]))
    # the vote (full energy) tuned on the out-of-fold maps (oof_vote_all.sbatch); the paper's vote in that run must
    # reproduce the paper's numbers
    ve = load(D9C / "oof" / "eval_samba_oof_vote.json")["datasets"]
    k0 = "v2:results/tune2/samba_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all.json"
    kd = "v2:results/tune2/samba_oof_DUTS-TR_mask_zoom_linear_paper_binary_all.json"
    for d, s, v in zip(SETS, sod, vote):
        assert abs(ve[d]["sod"]["Fmax"] - s) < 1e-9 and abs(ve[d][k0]["Fmax"] - v) < 1e-9, d
    vd = [ve[d][kd]["Fmax"] for d in SETS]
    bs = {**load(D9C / "oof" / "oof_vote.json"), **load(D9C / "oof" / "oof_vote_soc.json")}
    rows.append(["tuned vote, DUTS-TR, out-of-fold maps"] + [f3(v) for v in vd])
    rows.append([r"\quad $-$ Samba map"] + _diff_cells(bs, "dtr-sod", SETS, [a - b for a, b in zip(vd, sod)]))
    rows.append([r"\quad $-$ tuned vote (paper)"] + _diff_cells(bs, "dtr-gc", SETS, [a - b for a, b in zip(vd, vote)]))
    r4 = load(D9 / "samba_samft.json")["test"]
    ft_all = load(D9C / "oof" / "samba_oof_samft.json")
    ft = ft_all["test"]
    rows.append([r"fine-tuned decoder, MSRA-B4K (Table~\ref{tab:suppl_samft})"] + [f3(r4[d]["Fmax"]) for d in SETS])
    rows.append(["fine-tuned decoder, DUTS-TR, out-of-fold maps"] + [f3(ft[d]["Fmax"]) for d in SETS])
    bs = load(D9C / "oof" / "oof_samba_oof_samft_boot.json")
    rows.append([r"\quad $-$ Samba map"]
                + _diff_cells(bs, "x-sod", SETS, [ft[d]["Fmax"] - s for d, s in zip(SETS, sod)]))
    rows += _seed_rows(ft_all, bs, "samba_oof_samft", sod)
    fold = load(D9C / "oof" / "fold_models.json")
    rows.append(r"\midrule")
    rows.append(["Samba retrained on half of DUTS-TR (mean of the two)"]
                + [f3((fold["A"][d] + fold["B"][d]) / 2) for d in DS] + ["--"])
    cap = (r"Training on out-of-fold Samba maps of DUTS-TR ($\Fmax$). Samba is retrained with its official recipe "
           r"(ImageNet-initialized backbone, 50 epochs, last epoch, no selection on a test set) on each half of "
           r"DUTS-TR, and each model computes the maps of the other half. These out-of-fold maps are maps of images "
           r"the model has not seen, with the annotation convention of the benchmarks. SAM~2.1 (zoom-in prompt) is run "
           r"on them, and the head and the decoder of Table~\ref{tab:suppl_samft} are trained on them, selected on "
           r"MSOD and MSRA-B1K, and applied to the released Samba's maps of the benchmarks. The vote (with its "
           r"pairwise terms) is tuned on them with the paper's search. Head rows: means over three runs, except "
           r"$^{\dagger}$, the SOC value of the MSRA-B4K head, which is its first run only (Table~\ref{tab:suppl_soc}). The first decoder run stopped at the time limit of the job after 6 of its 8 "
           r"epochs, 3 epochs past its selected one (epoch 3). Two more decoder runs with other seeds, selected in "
           r"the same way, give the mean of three runs and the gains of runs 2 and 3. Rows ``$-$'': difference with its paired 95\% "
           r"bootstrap interval, $^{*}$: the interval excludes zero. Last row: the retrained models themselves on the "
           r"benchmarks.")
    (paper / "tables" / "suppl_oof.tex").write_text(
        table("tab:suppl_oof", cap, [""] + [SHORT.get(d, "SOC") for d in SETS], rows,
              "@{}l" + "c" * len(SETS) + "@{}", star=True), encoding="utf-8")
    print("wrote suppl_oof.tex")


def hr_native_table(paper):
    """Experiment 2: SAM at native resolution and HQ-SAM 2 on the high-resolution sets (hr_native_outline.py)."""
    d = load(D9C / "hr_native_outline.json")
    pm = {"birefnet": "BiRefNet", "isnet": "IS-Net"}
    cols = [("sod", "SOD, 1/2"), ("sam1k", "SAM, 1K"), ("native", "SAM, native"), ("hq1k", "HQ, 1K"),
            ("native_hq", "HQ, native")]
    rows, prev = [], None
    for k, v in d.items():
        m, ds = k.split(" ")
        if prev and prev != m:
            rows.append(r"\midrule")
        prev = m
        cells = []
        for c, _ in cols:
            x = v.get(c)
            cells += [f3(x["tiou_rel"]), f3(x["bf_rel"])] if x else ["--", "--"]
        rows.append([pm[m], ds] + cells + [f3(v[c]["F"]) if c in v else "--" for c in ("vote_1k", "vote_native")])
    hdr = ["SOD model", "Test set"] + ["tIoU", "BF"] * len(cols) + ["1K", "native"]
    groups = (" & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{lab}}}" for _, lab in cols)
              + r" & \multicolumn{2}{c}{Vote, $F$} \\" + "\n"
              + "".join(rf"\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(cols) + 1)))
    cap = (r"SAM at native resolution on the high-resolution test sets, scored at full resolution against the "
           r"full-resolution ground truth. 1K: the paper's pipeline on the copy with a longest side of 1024 pixels, "
           r"SAM's most confident mask upsampled. Native: SAM on $1024 \times 1024$ crops of the full-resolution "
           r"image along the boundary of the SOD mask (stride 768), each crop prompted with its part of the SOD map, "
           r"the most confident masks of the crops blended with Gaussian weights, and the SOD mask outside the crops. "
           r"HQ: HQ-SAM~2 in place of SAM~2.1. tIoU and BF use the paper's widths scaled to the image ($5s$ and $3s$ "
           r"pixels, $s$ = longest side / 1024). Right: mean per-image $F$ of the vote (paper's parameters, tuned on "
           r"DIS-VD) at full resolution, with the 1K masks and with the native crops (Table~\ref{m-tab:hr} of the paper gives "
           r"$\Fmax$ at 1K, so its values differ). --: not run (HQ-SAM~2 on native "
           r"crops only with BiRefNet on DIS, the vote on native crops only on DIS).")
    t = table("tab:suppl_hr_native", cap, hdr, rows, "@{}ll" + "c" * (2 * len(cols) + 2) + "@{}", star=True)
    first = " & ".join(hdr) + r" \\"
    assert t.count(first) == 1
    t = t.replace(first, groups + "\n" + first)
    (paper / "tables" / "suppl_hr_native.tex").write_text(t, encoding="utf-8")
    print("wrote suppl_hr_native.tex")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True)
    ap.add_argument("--only", nargs="+", default=["metrics"])
    args = ap.parse_args()
    paper = Path(args.paper)
    if "metrics" in args.only:
        metrics_table(paper)
    if "samft2" in args.only:
        samft2_table(paper)
    if "oof" in args.only:
        oof_table(paper)
    if "hr_native" in args.only:
        hr_native_table(paper)


if __name__ == "__main__":
    main()
