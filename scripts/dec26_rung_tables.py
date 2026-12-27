"""Dec 26 (reviews dec26 items 1-3): tables from results/dec26_rungs/rungs.json (scripts/dec26_rungs.py).

  tables/nonsam.tex          (main text) what needs SAM: the DUTS-TR heads with and without SAM's masks and with SAM's,
                             DINOv2's or no image embedding, and the adapted network with SAM's, DINOv2's or ImageNet's
                             encoder; gain over the Samba map at validation thresholds, nested 95% intervals
  tables/suppl_rungs.tex     every second-protocol rung with both prompts, F at validation thresholds and F^max
  tables/suppl_heldout_p2.tex the box prompt's held-out family (each rung minus the vote retuned on the box prompt's
                             masks), Holm over 18 tests per measure

  python -I scripts/dec26_rung_tables.py <paper dir>
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = Path(sys.argv[1])
# Dec 27: rungs_dec27.json adds the full DINOv2 head (dinofull); every Dec 26 value is unchanged in it
# (scripts/dec27_dinofull_rule.py checks this). Dec 27 evening: rungs_dec27b.json adds SAM's trunk with the rest at random
# (strunk) and the head with VST++-T's map in place of SAM's masks (vstt); every rungs_dec27.json value is unchanged in it
# (scripts/dec27b_rules.py checks this)
R = json.loads((ROOT / "results" / "dec26_rungs" / "rungs_dec27b.json").read_text())["datasets"]
SETS = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS", "HRSOD-TE-1k", "UHRSD-TE-1k", "THUR15K"]
SHORT = ["DUTS", "ECSSD", "OMRON", "PASCAL", "HKU", "HRSOD", "UHRSD", "THUR"]
HELD = SETS[5:]


def num(x):
    s = f"{x:+.3f}"
    if abs(x) < 5e-4:
        return ".000"
    return ("$-$" if s[0] == "-" else "$+$") + s[2:]


def cell(ds, key, meas="ftune", holm=False):
    v = R[ds][meas].get(key)
    if v is None:
        return "--"
    if holm:
        sig = v.get("p_holm2", 1.0) < .05
    else:
        sig = v["ci"][0] > 0 or v["ci"][1] < 0
    return num(v["mean"]) + ("$^{*}$" if sig else "")


def tabular(rows, ncols=8):
    head = [r"\toprule",
            r" & \multicolumn{5}{c}{benchmarks} & \multicolumn{3}{c}{held-out} \\" if ncols == 8 else "",
            r"\cmidrule(lr){2-6}\cmidrule(l){7-9}" if ncols == 8 else "",
            " & " + " & ".join(SHORT[:ncols]) + r" \\", r"\midrule"]
    return [r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}l" + "c" * ncols + "@{}}"] + \
        [h for h in head if h] + rows + [r"\botrule", r"\end{tabular}\end{adjustbox}"]


def nonsam():
    sec = lambda t: r"\multicolumn{9}{@{}l}{\emph{" + t + r"}} \\"
    rows = [sec("Head trained on DUTS-TR, with a frozen SAM (gain over the Samba map)")]
    for k, name in (("nosam", "no SAM input"), ("dinonm", "DINOv2's embedding only"),
                    ("dinofull", "DINOv2's full embedding only"),
                    ("embnm", "SAM's embedding only"), ("oof", "SAM's masks"), ("vstt", "VST++-T's map in place of SAM's masks"),
                    ("dino", "SAM's masks, DINOv2's embedding"), ("oofemb", "SAM's masks, SAM's embedding")):
        rows.append(name + " & " + " & ".join(cell(ds, f"{k}-sod") for ds in SETS) + r" \\")
    rows += [r"\midrule", sec("Adapted network trained on DUTS-TR, encoder with LoRA (gain over the Samba map)")]
    for k, name, meas in (("nonsam", r"ImageNet Hiera-L, 448 px$^{\dagger}$", "fmax"),
                          ("dlora", "DINOv2 ViT-L/14", "ftune"),
                          ("strunk", "SAM's encoder, all else new", "ftune"),
                          ("fresh", "SAM's encoder, new decoder", "ftune"),
                          ("lora", "SAM's encoder and decoder", "ftune")):
        rows.append(name + " & " + " & ".join(cell(ds, f"{k}-sod", meas) for ds in SETS) + r" \\")
    rows += [r"\midrule", sec("Paired differences")]
    for k, name in (("dinonm-embnm", "head, DINOv2's $-$ SAM's embedding"),
                    ("dinofull-embnm", "head, full DINOv2's $-$ SAM's embedding"),
                    ("dino-dinonm", "head, DINOv2, with $-$ without masks"),
                    ("dlora-lora", "adapted, DINOv2 $-$ SAM"),
                    ("dlora-fresh", "adapted, DINOv2 $-$ SAM, new decoders"),
                    ("strunk-dlora", "adapted, SAM $-$ DINOv2, all else new"),
                    ("vstt-oof", "head, VST++-T's map $-$ SAM's masks")):
        rows.append(name + " & " + " & ".join(cell(ds, k) for ds in SETS) + r" \\")
    cap = (r"What needs SAM in the second protocol. Gains over the Samba map of networks trained on DUTS-TR with Samba's "
           r"out-of-fold maps, and paired differences, each output binarized at its threshold from the validation "
           r"images MSOD and MSRA-B1K, means of three runs. Heads without SAM's masks get Samba's map and the image, "
           r"plus an image embedding where named, DINOv2's reduced to 256 channels at 448 pixels or in full (1024 channels at "
           r"896 pixels), or VST++-T's out-of-fold map in place of SAM's masks. The adapted network is SAM~2.1's architecture with the named "
           r"encoder trained with LoRA, and except for SAM's own its decoder starts at random, as do its neck and prompt branch for DINOv2's and where named for SAM's. $^{*}$, the 95\% bootstrap "
           r"interval over images, nested over runs, excludes zero (not corrected). $^{\dagger}$ under $\Fmax$ on the "
           r"benchmarks only, since it was not evaluated on the validation and held-out images "
           r"(Sect.~\ref{sec:suppl_nonsam}). Table~\ref{tab:suppl_rungs} gives $\Fmax$.")
    body = [r"\begin{table*}[t]", r"\caption{" + cap + "}", r"\label{tab:nonsam}", r"\centering", r"\footnotesize",
            r"\setlength{\tabcolsep}{3pt}"] + tabular(rows) + [r"\end{table*}", ""]
    (PAPER / "tables" / "nonsam.tex").write_text("\n".join(body), encoding="utf-8")
    return "\n".join(body)


def rungs():
    groups = [("vote", "vote (first protocol)", "vote_p2"), ("conf", "SAM's most confident mask", "conf_p2"),
              ("head", "our head (first run)", "head_p2"), ("dec4k", "decoder, MSRA-B4K", "dec4k_p2"),
              ("oof", "head, DUTS-TR", "oof_p2"), ("oofemb", r"\quad with SAM's embedding", "oofemb_p2"),
              ("dec", "decoder, DUTS-TR", "dec_p2"), ("lora", r"\quad with LoRA", "lora_p2"),
              ("dino", "head, DUTS-TR, DINOv2 embedding", None), ("colreg", "head, DUTS-TR, color regions", None),
              ("dinonm", "head, DUTS-TR, DINOv2, no masks", None),
              ("dinofull", "head, DUTS-TR, full DINOv2, no masks", None), ("vstt", "head, DUTS-TR, VST++-T map", None), ("embnm", "head, DUTS-TR, SAM emb., no masks", None),
              ("nosam", "head, DUTS-TR, no SAM input", None), ("dlora", "DINOv2 + LoRA", None),
              ("fresh", "SAM + LoRA, new decoder", None), ("strunk", "SAM trunk + LoRA, all else new", None), ("nonsam", "ImageNet Hiera + LoRA", None)]
    rows = []
    for meas, title in (("ftune", "validation thresholds"), ("fmax", r"$\Fmax$")):
        rows.append(r"\multicolumn{9}{@{}l}{\emph{Gain over the Samba map, " + title + r"}} \\")
        for k, name, k2 in groups:
            key = "conf_p2" if k == "conf" else k
            if k != "conf":
                rows.append(name + ", our prompt" * (k2 is not None) + " & "
                            + " & ".join(cell(ds, f"{key}-sod", meas) for ds in SETS) + r" \\")
            if k2:
                rows.append((name if k == "conf" else r"\quad box prompt") + (", box prompt" if k == "conf" else "")
                            + " & " + " & ".join(cell(ds, f"{k2}-sod", meas) for ds in SETS) + r" \\")
        if meas == "ftune":
            rows.append(r"\midrule")
    cap = (r"Every second-protocol rung for Samba with our prompt and with the box prompt, and the controls, as the gain "
           r"over the Samba map at validation thresholds (each output binarized at its threshold from MSOD and MSRA-B1K) "
           r"and under $\Fmax$. Three-run means, except our first-protocol head, of which the held-out sets have the "
           r"first run only. $^{*}$, the 95\% bootstrap interval over images, nested over runs, excludes zero (not "
           r"corrected). ``--'', not run on that set or no validation maps kept.")
    body = [r"\begin{table*}[p]", r"\caption{" + cap + "}", r"\label{tab:suppl_rungs}", r"\centering", r"\scriptsize",
            r"\setlength{\tabcolsep}{2.5pt}"] + tabular(rows) + [r"\end{table*}", ""]
    (PAPER / "tables" / "suppl_rungs.tex").write_text("\n".join(body), encoding="utf-8")
    return "\n".join(body)


def heldout_p2():
    rows = []
    hdr = r" & \multicolumn{2}{c}{HRSOD-TE} & \multicolumn{2}{c}{UHRSD-TE} & \multicolumn{2}{c}{THUR15K} \\"
    sub = r" & $\Fmax$ & val. & $\Fmax$ & val. & $\Fmax$ & val. \\"
    rows.append(r"vote, box prompt $-$ Samba map & " + " & ".join(
        x for ds in HELD for x in (cell(ds, "vote_p2-sod", "fmax"), cell(ds, "vote_p2-sod", "ftune"))) + r" \\")
    rows.append(r"vote, box prompt $-$ our vote & " + " & ".join(
        x for ds in HELD for x in (cell(ds, "vote_p2-vote", "fmax"), cell(ds, "vote_p2-vote", "ftune"))) + r" \\")
    rows += [r"\midrule", r"\multicolumn{7}{@{}l}{\emph{rung, box prompt $-$ vote, box prompt}} \\"]
    for k, name in (("head_p2", "our fusion head"), ("conf_p2", "SAM's mask"), ("oof_p2", "DUTS-TR head"),
                    ("oofemb_p2", r"\quad with SAM's embedding"), ("dec_p2", "DUTS-TR decoder"),
                    ("lora_p2", r"\quad with LoRA")):
        rows.append(name + " & " + " & ".join(
            x for ds in HELD for x in (cell(ds, f"{k}-vote_p2", "fmax", True), cell(ds, f"{k}-vote_p2", "ftune", True)))
                    + r" \\")
    cap = (r"The held-out family with the box prompt for Samba, a secondary family fixed after the first "
           r"(Table~\ref{m-tab:heldout}) was known: each rung, with SAM's masks or adapted with the box prompt, minus the "
           r"vote retuned on the box prompt's masks, under $\Fmax$ and at validation thresholds (val.). $^{*}$, "
           r"significant after Holm's correction over the 18 tests of each measure (paired bootstrap over images, 2000 "
           r"resamples, nested over runs). First two rows, the vote's own gains ($^{*}$, 95\% interval excludes zero).")
    body = [r"\begin{table}[t]", r"\caption{" + cap + "}", r"\label{tab:suppl_heldout_p2}", r"\centering",
            r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
            r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lcccccc@{}}", r"\toprule", hdr, sub,
            r"\midrule"] + rows + [r"\botrule", r"\end{tabular}\end{adjustbox}", r"\end{table}", ""]
    (PAPER / "tables" / "suppl_heldout_p2.tex").write_text("\n".join(body), encoding="utf-8")
    return "\n".join(body)


if __name__ == "__main__":
    print(nonsam())
    print(rungs())
    print(heldout_p2())
