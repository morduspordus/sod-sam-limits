"""Dec 26 (review dec26 r3 M1): standard SAM-side refinements of the box prompt for the vote with Samba
(tables/suppl_samside.tex). Each vote is retuned with the paper's search on all 5167 tuning images (dec25_prompt
tune.sbatch); binary, so its F^max is its F at any threshold. Gains over the Samba map and differences to our vote,
paired 95% bootstrap over images (results/dec25_prompt/psweep_<prompt>.json; the box prompt's vote from
results/dec26_measures/measures.json). Checks: each vote's F equals the Samba map's plus its gain (1e-9) and the
measures json's sod and vote values equal the sweep's (1e-9).

  python -I scripts/dec26_samside_table.py <paper dir>
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = Path(sys.argv[1])
DS = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
M = json.loads((ROOT / "results" / "dec26_measures" / "measures.json").read_text())["models"]["samba"]["datasets"]
TUNE = ROOT / "results" / "dec25_prompt"
VARIANTS = [("mask_zoom_logit_box_it2", r"box prompt, two rounds of mask feedback"),
            ("mask_zoom_logit_box_hq", r"box prompt, HQ-SAM~2"),
            ("mask_zoom_logit_box_unc", r"box prompt, uncertainty points")]          # Dec 27, review dec26c item 2


def num(x, star):
    s = f"{x:+.3f}"
    s = ".000" if abs(x) < 5e-4 else ("$-$" if s[0] == "-" else "$+$") + s[2:]
    return s + ("$^{*}$" if star else "")


rows = []
sod = {d: M[d]["rows"]["sod"]["Fmax"] for d in DS}
for key, name in (("vote", "our prompt"), ("vote_p2", "box prompt")):
    g = [M[d]["diff"][f"{key}-sod"]["Fmax"] for d in DS]
    o = [M[d]["diff"]["vote_p2-vote"]["Fmax"] if key == "vote_p2" else None for d in DS]
    rows.append((name, [num(x[0], x[1] > 0 or x[2] < 0) for x in g],
                 [num(x[0], x[1] > 0 or x[2] < 0) if x else "--" for x in o]))
for p, name in VARIANTS:
    j = json.loads((TUNE / f"psweep_{p}.json").read_text())
    t = json.loads((TUNE / f"samba_MSOD+MSRA-B1K+MSRA-B4K_{p}_linear_paper_binary_all.json").read_text())
    assert t["prompt"] == p and t["tune"]["n"] == 5167, (p, t["prompt"])
    g, o = [], []
    for d in DS:
        a, b = j["v-sod/" + d], j["v-p/" + d]
        lo, hi = a["F_ci"] if "F_ci" in a else a["ci"]
        g.append(num(a["F_diff"], lo > 0 or hi < 0))
        lo, hi = b["F_ci"] if "F_ci" in b else b["ci"]
        o.append(num(b["F_diff"], lo > 0 or hi < 0))
        vote = sod[d] + a["F_diff"]
        assert abs(vote - (M[d]["rows"]["vote"]["Fmax"] + b["F_diff"])) < 1e-9, (p, d)
    rows.append((name, g, o))
body = [r"\begin{table}[t]",
        r"\caption{SAM-side refinements of the box prompt for the vote with Samba, two rounds of iterative mask "
        r"feedback (SAM's highest-scoring low-resolution mask fed back as its mask input, with the same box), "
        r"HQ-SAM~2~\cite{ke2023hqsam} in place of SAM~2.1, and uncertainty-driven points added to the box (positive "
        r"points in the map's confident object components, negative points in its confident background inside the box, "
        r"none where the map is uncertain). Each vote is retuned with the paper's search on the 5167 "
        r"tuning images and is binary, so its $\Fmax$ is its $F$ at any threshold. Upper block, gain over the Samba "
        r"map; lower block, difference to our vote. $^{*}$, the paired 95\% bootstrap interval over images excludes "
        r"zero.}",
        r"\label{tab:suppl_samside}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{@{}lccccc@{}}", r"\toprule",
        r"Vote with & DUTS & ECSSD & OMRON & PASCAL & HKU \\", r"\midrule",
        r"\multicolumn{6}{@{}l}{\emph{Gain over the Samba map}} \\"]
body += [n + " & " + " & ".join(g) + r" \\" for n, g, _ in rows]
body += [r"\midrule", r"\multicolumn{6}{@{}l}{\emph{Difference to our vote}} \\"]
body += [n + " & " + " & ".join(o) + r" \\" for n, _, o in rows[1:]]
body += [r"\botrule", r"\end{tabular}\end{adjustbox}", r"\end{table}", ""]
(PAPER / "tables" / "suppl_samside.tex").write_text("\n".join(body), encoding="utf-8")
print("\n".join(body))
