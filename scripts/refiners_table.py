"""Supplementary table: CascadePSP and SAMRefiner from the SOD map binarized at a threshold tuned on the tuning images,
and SAMRefiner with SAM 2.1 (results/dec10/refiners/, run_refiners_tuned.py + refiners_score.sbatch).

  python scripts/refiners_table.py --paper ../../Papers/VisualComputer2026
"""
import argparse
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results" / "dec10" / "refiners"
DS = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
NAME = {"samba": "Samba", "selfreformer": "SelfReformer"}
THR = {"samba": 231, "selfreformer": 199}


def f3(v):
    return f"{v:.3f}"[1:]


def sg(v):
    r = round(v, 3)
    return ".000" if r == 0 else ("+" if r > 0 else "$-$") + f"{abs(r):.3f}"[1:]


def fmax(path):
    d = json.loads(path.read_text())["datasets"]
    return [d[s]["map"]["Fmax"] for s in DS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True)
    args = ap.parse_args()
    thr = json.loads((R / "thresholds.json").read_text())
    rows = []
    for m in ("samba", "selfreformer"):
        t = THR[m]
        assert str(t) in json.dumps(thr[m]) if m in thr else True, (m, thr)
        b = json.loads((R / f"refiners_{m}.json").read_text())
        vote = fmax(R / f"eval_maps_{m}_gc_p0.json")
        meth = [("cascadepsp", "CascadePSP"), ("samrefiner", "SAMRefiner (SAM ViT-H)"), ("samrefiner21", "SAMRefiner (SAM~2.1)")]
        rows.append([rf"{NAME[m]}, tuned vote (paper)"] + [f3(v) for v in vote])
        for key, lab in meth:
            f = fmax(R / f"eval_maps_{m}_{key}_t{t}.json")
            for i, s in enumerate(DS):                      # the bootstrap's observed gain must equal the score files'
                assert abs(b[f"{key}-gc/{s}"]["F_diff"] - (f[i] - vote[i])) < 1e-6, (m, key, s)
            cells = []
            for s, v in zip(DS, f):
                st = lambda r: r"$^{*}$" if r["F_ci"][0] > 0 or r["F_ci"][1] < 0 else ""
                rs, rg = b[f"{key}-sod/{s}"], b[f"{key}-gc/{s}"]
                cells.append(f"{f3(v)} ({sg(rs['F_diff'])}{st(rs)} / {sg(rg['F_diff'])}{st(rg)})")
            rows.append([rf"\quad {lab}"] + cells)
        if m == "samba":
            rows.append(r"\midrule")
    cap = (r"The generic refiners of Table~\ref{tab:samrefiner} from a tuned input ($\Fmax$). The SOD map is binarized at "
           r"the threshold that maximizes its $F$ on the tuning images MSOD and MSRA-B1K (231/255 for Samba, 199/255 for "
           r"SelfReformer, against 127/255 in Table~\ref{tab:samrefiner}), and then refined. SAMRefiner with SAM~2.1 "
           r"replaces SAM ViT-H by the SAM~2.1 Hiera-L model of the paper and leaves SAMRefiner's prompts and iterations "
           r"unchanged. In parentheses: the difference from the SOD map and from the tuned vote, with $^{*}$ where its "
           r"paired 95\% bootstrap interval over images excludes zero.")
    hdr = " & " + " & ".join(["DUTS-TE", "ECSSD", "OMRON", "PASCAL", "HKU-IS"]) + r" \\"
    lines = [r"\begin{table*}[t]", r"\caption{" + cap + "}", r"\label{tab:suppl_refiners_tuned}", r"\centering",
             r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
             r"\begin{tabular}{@{}lccccc@{}}", r"\toprule", hdr, r"\midrule"]
    lines += [r if isinstance(r, str) else " & ".join(r) + r" \\" for r in rows]
    lines += [r"\botrule", r"\end{tabular}", "}", r"\end{table*}"]
    (Path(args.paper) / "tables" / "suppl_refiners_tuned.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote suppl_refiners_tuned.tex")
    print(json.dumps(thr)[:300])


if __name__ == "__main__":
    main()
