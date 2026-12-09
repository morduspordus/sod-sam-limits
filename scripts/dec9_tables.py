"""LaTeX tables of the Dec 9 analyses (third review round), from the cluster outputs copied to results/dec9/
(~/sodsam/up/dec9 of jobs/dec9/*.sbatch) and the local results:

  suppl_nulls.tex       the vote for Samba with SAM's masks and with SAM-free masks (null.sbatch: permuted SAM
                        masks, Samba's own TTA variants, three other SOD models), and the TTA / ensemble
                        baselines (tta.sbatch, tta_eval.py)
  suppl_soc.tex         SOC under the frozen protocol (soc.sbatch)
  suppl_sam_embed.tex   the fusion head with SAM's image embedding against the paper's head (head_emb.sbatch)
  suppl_gt_ceiling.tex  SAM prompted with the ground truth (gt.sbatch, sam_gt_ceiling.py)

  python -I scripts/dec9_tables.py --paper <paper dir> [--only nulls soc embed gt]
"""
import argparse
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1] / "results"
D9 = RES / "dec9"
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
SHORT = {"DUTS-TE": "DUTS-TE", "ECSSD": "ECSSD", "DUT-OMRON": "OMRON", "PASCAL-S": "PASCAL", "HKU-IS": "HKU-IS"}


def f3(x):
    return f"{x:.3f}"[1:] if 0 <= x < 1 else f"{x:.3f}"


def sg(x):
    s = f"{abs(x):.3f}"[1:]
    return s if s == ".000" else ("+" if x >= 0 else "$-$") + s


def load(p):
    return json.loads(Path(p).read_text())


def eval_rows(path):
    """fuse_eval output: {"sod": [...], "sam": [...], "vote": [...]} F^max per benchmark (vote = the v2: entry)."""
    d = load(path)["datasets"]
    out = {}
    for key, name in (("sod", "sod"), ("sam_conf", "sam"), ("v2:", "vote")):
        vals = []
        for b in BENCH:
            hits = [v["Fmax"] for k, v in d[b].items() if k.startswith(key)]
            assert len(hits) <= 1, (path, b, key, hits)
            vals.append(hits[0] if hits else None)
        if all(v is not None for v in vals):
            out[name] = vals
        else:
            assert key == "sam_conf" and not any(v is not None for v in vals), (path, key, vals)   # sod, vote required
    return out


def table(label, caption, header, rows, colspec=None, star=False):
    env = "table*" if star else "table"
    lines = [rf"\begin{{{env}}}[t]", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{" + (colspec or "@{}l" + "c" * (len(header) - 1) + "@{}") + "}",
             r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(r if isinstance(r, str) else " & ".join(r) + r" \\")
    lines += [r"\botrule", r"\end{tabular}", rf"\end{{{env}}}"]
    return "\n".join(lines) + "\n"


def nulls(paper):
    paper_vote = eval_rows(RES / "eval_samba_zoom_5300.json")                  # the paper's Table 2 vote
    sod = paper_vote["sod"]
    rows = [["SOD map (Samba)"] + [f3(v) for v in sod]]
    gains = {}

    def add(name, vals):
        gains[name] = [v - s for v, s in zip(vals, sod)]
        rows.append([name] + [f"{f3(v)} ({sg(g)})" for v, g in zip(vals, gains[name])])
    rows.append(r"\multicolumn{6}{@{}l}{\emph{Tuned vote (as in the paper) with three masks from}} \\")
    add("SAM (the paper's vote)", paper_vote["vote"])
    for kind, name in (("perm", "SAM, of another image"), ("tta", "Samba's TTA variants"),
                       ("ens", "MDSAM, VSCode-S, VST++-B")):
        p = D9 / f"eval_samba_null_{kind}.json"
        if p.exists():
            e = eval_rows(p)
            assert all(abs(a - b) < 1e-9 for a, b in zip(e["sod"], sod)), f"null_{kind}: SOD map differs from the paper's"
            add(name, e["vote"])
    tta = D9 / "tta_eval_samba.json"
    if tta.exists() and all(b in load(tta) for b in BENCH):
        t = load(tta)
        assert all(abs(t[b]["sod"]["Fmax"] - s) < 1e-9 for b, s in zip(BENCH, sod)), "tta_eval: SOD map differs"
        rows.append(r"\midrule")
        rows.append(r"\multicolumn{6}{@{}l}{\emph{Without SAM: mean of the Samba map and}} \\")
        for key, name in (("tta_flip", "its flipped-input map"), ("tta_all", "its flipped, 384 and 512 px maps"),
                          ("ens_vstpp", "the VST++-B map"), ("ens_vscode", "the VSCode-S map"),
                          ("ens_mdsam", "the MDSAM map")):
            if all(key in t[b] for b in BENCH):
                add(name, [t[b][key]["Fmax"] for b in BENCH])
    cap = (r"How large is a gain of a few thousandths? $\Fmax$ for Samba, with the change from the Samba map in "
           r"parentheses. The vote is tuned exactly as in the paper (all 5167 tuning images), with SAM's three masks "
           r"replaced by three other masks: SAM's masks of another image of the same dataset (a random derangement, "
           r"resized), Samba's own maps for the flipped image and at input sizes 384 and 512 (each at half its "
           r"maximum), or the maps of three other SOD models (at half their maximum). The bottom rows average the Samba "
           r"map with other maps, without tuning.")
    (paper / "tables" / "suppl_nulls.tex").write_text(
        table("tab:suppl_nulls", cap, ["Masks"] + [SHORT[b] for b in BENCH], rows, "@{}lccccc@{}", star=True),
        encoding="utf-8")
    print("nulls:", {k: [round(x, 4) for x in v] for k, v in gains.items()})


def soc(paper):
    rows, info = [], {}
    for m, name in (("samba", "Samba"), ("selfreformer", "SelfReformer")):
        e = load(D9 / f"eval_{m}_soc.json")["datasets"]["SOC-Val"]
        sod = e["sod"]["Fmax"]
        sam = e["sam_conf"]["Fmax"]
        vote = [v["Fmax"] for k, v in e.items() if k.startswith("v2:")]
        assert len(vote) == 1
        head = load(D9 / f"{m}_hz_soc.json")["test"]["SOC-Val"]["Fmax"]
        bs = load(D9 / f"soc_{m}.json")
        n = e["sod"]["n"]
        def ci(key):
            r = bs[f"{key}/SOC-Val"]
            star = "$^{*}$" if r["F_ci"][0] > 0 or r["F_ci"][1] < 0 else ""
            return f"{sg(r['F_diff'])}{star} [{sg(r['F_ci'][0])}, {sg(r['F_ci'][1])}]"
        assert abs(bs["gc-sod/SOC-Val"]["F_diff"] - (vote[0] - sod)) < 1e-6, "bootstrap and eval disagree (vote)"
        rows.append([name, str(int(n)), f3(sod), f3(sam), f3(vote[0]), f3(head), ci("gc-sod"), ci("head-sod")])
        info[m] = {"sod": sod, "sam": sam, "vote": vote[0], "head": head, "n": n}
    cap = (r"SOC~\cite{fan2018soc} under the frozen protocol ($\Fmax$). SOC's public release has masks for its "
           r"validation set, whose images with a salient object we use ($n$). Nothing was tuned or chosen on SOC: "
           r"the SOD maps come from the released weights, SAM uses the zoom-in prompt, the vote the paper's parameters, "
           r"and the head is the paper's first training run. Gains over the SOD map with paired 95\% bootstrap "
           r"intervals; $^{*}$: the interval excludes zero.")
    (paper / "tables" / "suppl_soc.tex").write_text(
        table("tab:suppl_soc", cap, ["SOD model", "$n$", "SOD map", "SAM", "Vote", "Head", "Vote $-$ SOD", "Head $-$ SOD"],
              rows, star=True), encoding="utf-8")
    print("soc:", info)


def embed(paper):
    rows, info = [], {}
    for m, name in (("samba", "Samba"), ("selfreformer", "SelfReformer")):
        base = np.array([[load(RES / "heads" / f"{m}_hz{s}.json")["test"][b]["Fmax"] for b in BENCH]
                         for s in ("", "_s1", "_s2")])
        emb = np.array([[load(D9 / f"{m}_hz_emb_s{s}.json")["test"][b]["Fmax"] for b in BENCH] for s in (0, 1, 2)])
        sod = eval_rows(RES / f"eval_{m}_zoom_5300.json")["sod"]
        rows.append([f"{name}, SOD map"] + [f3(v) for v in sod])
        rows.append([f"{name}, head (paper)"] + [f"{f3(a)} $\\pm$ {f3(s)}" for a, s in zip(base.mean(0), base.std(0))])
        rows.append([f"{name}, head + SAM features"] + [f"{f3(a)} $\\pm$ {f3(s)}" for a, s in zip(emb.mean(0), emb.std(0))])
        rows.append([f"{name}, difference"] + [sg(d) for d in emb.mean(0) - base.mean(0)])
        if m == "samba":
            rows.append(r"\midrule")
        info[m] = {"diff": (emb.mean(0) - base.mean(0)).round(4).tolist(), "emb_minus_sod": (emb.mean(0) - sod).round(4).tolist()}
    cap = (r"The fusion head with SAM's frozen image features ($\Fmax$, mean $\pm$ standard deviation over three "
           r"training runs). SAM~2.1's image embedding ($256 \times 64 \times 64$, of the whole image) is projected by "
           r"$1 \times 1$ convolutions and concatenated to the input of the head's two coarsest encoder levels; all "
           r"else is as in the paper (trained on MSRA-B4K, epoch selected on MSOD and MSRA-B1K). The last row of each "
           r"block is the difference of the means.")
    (paper / "tables" / "suppl_sam_embed.tex").write_text(
        table("tab:suppl_sam_embed", cap, [""] + [SHORT[b] for b in BENCH], rows, "@{}lccccc@{}", star=True),
        encoding="utf-8")
    print("embed:", info)


def gt(paper):
    g = load(D9 / "sam_gt_ceiling.json")
    rep = load(RES / "review2" / "report_samba.json")
    rows = []
    for key, name in (("conf", "SAM, most confident mask"), ("oracle", "SAM, best of its three masks"),
                      ("pmean_t128", "SAM, mean probability at 1/2"), ("pmean_best", "SAM, mean prob., best threshold")):
        rows.append([name] + [f3(g[b][meas][key]) for b in BENCH for meas in ("tiou5", "bf")])
    rows.append(r"\midrule")
    rows.append(["Samba map at 1/2 (Table~5)"] + [f3(rep[b]["boundary"]["sod"][meas]["t128"]) for b in BENCH
                                                  for meas in ("tiou5", "bf")])
    header = ["Prompted with the ground truth"] + [f"\\multicolumn{{2}}{{c}}{{{SHORT[b]}}}" for b in BENCH]
    sub = " & " + " & ".join(["tIoU & BF"] * len(BENCH)) + r" \\"
    cap = (r"SAM~2.1 prompted with the ground-truth mask itself (zoom-in prompt, the mask as the $0/255$ mask "
           r"prompt), scored against the same ground truth: the best outline SAM can give when it is told the "
           r"right region. ``Best of its three masks'' picks per image the mask with the highest IoU, and ``best "
           r"threshold'' is chosen on these images (both optimistic). Bottom: the Samba map at one half, from "
           r"Table~5 of the paper. tIoU and BF as there.")
    body = table("tab:suppl_gt_ceiling", cap, header, [sub.strip()] + rows, "@{}l" + "cc" * len(BENCH) + "@{}", star=True)
    (paper / "tables" / "suppl_gt_ceiling.tex").write_text(body, encoding="utf-8")
    print("gt ceiling:", {b: {m: {k: round(v, 3) for k, v in g[b][m].items() if k != "pmean_best_thr"}
                              for m in ("tiou5", "bf")} for b in BENCH})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True)
    ap.add_argument("--only", nargs="*", default=["nulls", "soc", "embed", "gt"])
    args = ap.parse_args()
    paper = Path(args.paper)
    for name in args.only:
        {"nulls": nulls, "soc": soc, "embed": embed, "gt": gt}[name](paper)


if __name__ == "__main__":
    main()
