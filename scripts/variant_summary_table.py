"""Builds tables/suppl_variant_summary.tex: per group of variants, the best variant minus its reference
(Fmax, from the rounded entries of the source tables), per SOD model and benchmark. Reads the source tables
of the supplement (abl_gc, suppl_prompt, suppl_sam3, suppl_variants_Fmax, suppl_negative_Fmax, abl_head,
suppl_sam_embed, suppl_refiners_tuned) and writes Table S1 next to them.

  python scripts/variant_summary_table.py --paper <paper dir>
"""
import argparse
import pathlib
import re

_ap = argparse.ArgumentParser()
_ap.add_argument("--paper", required=True, help="paper directory with tables/")
T = pathlib.Path(_ap.parse_args().paper) / "tables"
NUM = re.compile(r"(?<![\d$])(\.\d{3})")

def rows(name):
    """{block: {label: [numbers]}} for a table with SelfReformer / Samba blocks (or multirow model column)."""
    out, block = {}, None
    for line in (T / f"{name}.tex").read_text(encoding="utf-8").splitlines():
        if "SelfReformer" in line and "&" not in line.split("SelfReformer")[0][-3:] and ("emph" in line or "multirow" in line):
            block = "SR"
        if "Samba" in line and ("emph" in line or "multirow" in line):
            block = "SB"
        if "&" not in line or block is None:
            continue
        cells = [c.strip() for c in line.rstrip("\\ ").split("&")]
        nums = [float(m) for c in cells for m in NUM.findall(c.split("(")[0])][:5]
        label = " | ".join(c for c in cells if c and not NUM.search(c.split("(")[0]))
        out.setdefault(block, []).append((label, nums, cells))
    return out

def best(diffs):
    return [max(col) for col in zip(*diffs)]

res = {}   # group -> model -> list of 5 (or 3) diffs
# 1. energy terms, prompt, SAM version (abl_gc: reference full energy)
g = rows("abl_gc")
for m in ("SR", "SB"):
    d = {l.split(" | ")[0]: n for l, n, _ in g[m]}
    ref = d["full energy"]
    res.setdefault("energy", {})[m] = best([[a - b for a, b in zip(d[k], ref)] for k in ("vote alone (no pairwise terms)", "vote + Potts terms", "lookup-table vote")])
    res.setdefault("prompt", {})[m] = [[a - b for a, b in zip(d[k], ref)] for k in ("plain prompt", "plain prompt, HQ-SAM 2")]
# prompt encodings (suppl_prompt: vote rows, reference soft vote)
g = rows("suppl_prompt")
for m in ("SR", "SB"):
    votes = [n for l, n, c in g[m] if c[-6] == "Vote" or "Vote" in c[:3] or l.endswith("Vote")]
    ref, others = votes[0], votes[1:]
    res["prompt"][m] += [[a - b for a, b in zip(o, ref)] for o in others]
# SAM 3 (suppl_sam3: vote 3 minus vote 2.1)
g = rows("suppl_sam3")
for m in ("SR", "SB"):
    lines = g[m]
    for i, (l, n, c) in enumerate(lines):
        if "Vote" in l:
            v21, v3 = n, lines[i + 1][1]
    res["prompt"][m].append([a - b for a, b in zip(v3, v21)])
    res["prompt"][m] = best(res["prompt"][m])
# 3. post-processing variants (three benchmarks: DUTS-TE, DUT-OMRON, PASCAL-S)
txt = (T / "suppl_variants_Fmax.tex").read_text(encoding="utf-8").splitlines()
pp = {}
for line in txt:
    if "&" in line and NUM.search(line):
        cells = [c.strip() for c in line.rstrip("\\ ").split("&")]
        pp[cells[0]] = [float(x) for x in cells[1:7]]
paper = pp["Vote, paper (tuned on 5167 images)"]
small = pp["Vote, tuned on MSOD + MSRA-B1K"]
reuse = ("Expected-$F$ decision", "Learned candidate ranker", "Cut-in-the-loop", "Calibrated soft output")
diffs = []
for k, v in pp.items():
    if k.startswith("Vote, "):
        continue
    ref = paper if k.startswith(reuse) else small
    diffs.append([a - b for a, b in zip(v, ref)])
b6 = best(diffs)
res["post"] = {"SR": [b6[0], None, b6[1], b6[2], None], "SB": [b6[3], None, b6[4], b6[5], None]}
# 4. plain-prompt variants (reference: linear unary)
g = rows("suppl_negative_Fmax")
for m in ("SR", "SB"):
    d = {l: n for l, n, _ in g[m]}
    ref = d["reference: linear unary"]
    res.setdefault("plain", {})[m] = best([[a - b for a, b in zip(n, ref)] for l, n in d.items() if not l.startswith("reference")])
# 5. head ablations (single runs, reference full input; the no-SAM row is the control, not a variant)
g = rows("abl_head")
for m in ("SR", "SB"):
    d = {l: n for l, n, _ in g[m]}
    ref = d["full input"]
    res.setdefault("head", {})[m] = best([[a - b for a, b in zip(d[k], ref)] for k in ("no image", "no SOD map", "trained on DUTS-TR", "plain prompt")])
# head + SAM features (difference of three-run means, as printed)
for line in (T / "suppl_sam_embed.tex").read_text(encoding="utf-8").splitlines():
    if ", difference" in line:
        m = "SB" if line.startswith("Samba") else "SR"
        vals = [float(x.replace("$-$", "-").replace("+", "")) for x in [c.strip().rstrip("\\ ").strip() for c in line.split("&")[1:]]]
        res["head"][m] = [max(a, b) for a, b in zip(res["head"][m], vals)]
# 6. generic refiners from a tuned input, minus the paper's vote (second number in parentheses)
cur = None
for line in (T / "suppl_refiners_tuned.tex").read_text(encoding="utf-8").splitlines():
    if line.startswith("Samba"): cur = "SB"
    if line.startswith("SelfReformer"): cur = "SR"
    if line.startswith("\\quad"):
        vs = [float(x.replace("$-$", "-").replace("+", "")) for x in re.findall(r"/ ([^)]*?)(?:\$\^\{\*\}\$)?\)", line)]
        res.setdefault("refine", {}).setdefault(cur, []).append(vs)
for m in ("SR", "SB"):
    res["refine"][m] = best(res["refine"][m])

GROUPS = [
 ("energy", "Energy terms", "3"), ("prompt", "Prompt, SAM version", "7"), ("post", "Post-processing", "13"),
 ("plain", "Plain-prompt vote", "10"), ("head", "Head variants", "5"), ("refine", "Refiners, tuned input", "3"),
]
def f(x):
    if x is None: return "--"
    r = round(x, 3)
    if abs(r) < 5e-4: return ".000"
    return ("$+$" if r > 0 else "$-$") + f"{abs(r):.3f}"[1:]
lines = [r"\begin{table*}[t]",
 r"\caption{All variants at a glance. For each group, the largest gain of any of its variants over the group's reference, per SOD model and benchmark ($\Fmax$, from the rounded entries of the source tables, so within .001 of the unrounded differences). A positive entry means that at least one variant of the group beats its reference there. Each group's variants and reference are as in its source table, and the head groups use single training runs, except SAM features (means over three). The groups, with their references, are the vote alone, with Potts terms, and as a lookup table against the full energy (Table~\ref{tab:abl_gc}), the plain prompt, HQ-SAM~2, SAM~3 and four prompt encodings against the paper's prompt with SAM~2.1 (Tables~\ref{tab:abl_gc}, \ref{tab:suppl_prompt} and~\ref{tab:suppl_sam3}), thirteen post-processing variants of the final vote, evaluated on three benchmarks only, against their vote (Table~\ref{tab:suppl_variants_Fmax}), ten variants of the plain-prompt vote against the linear vote (Table~\ref{tab:suppl_negative_Fmax}), the head without the image or the SOD map, trained on DUTS-TR, with the plain prompt or with SAM's image features against the paper's head (Tables~\ref{tab:abl_head} and~\ref{tab:suppl_sam_embed}), and three generic refiners from a tuned input against the paper's vote (Table~\ref{tab:suppl_refiners_tuned}).}",
 r"\label{tab:suppl_variant_summary}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2pt}",
 r"\begin{tabular}{@{}lc*{10}{c}@{}}", r"\toprule",
 r"Group & $n$ & \multicolumn{5}{c}{Samba} & \multicolumn{5}{c}{SelfReformer} \\",
 r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}",
 r" & & DUTS & ECSSD & OMRON & PASCAL & HKU & DUTS & ECSSD & OMRON & PASCAL & HKU \\", r"\midrule"]
for key, name, n in GROUPS:
    lines.append(f"{name} & {n} & " + " & ".join(f(x) for x in res[key]["SB"]) + " & " + " & ".join(f(x) for x in res[key]["SR"]) + " \\\\")
lines += [r"\botrule", r"\end{tabular}", r"\end{table*}"]
out = "\r\n".join(lines) + "\r\n"
(T / "suppl_variant_summary.tex").write_bytes(out.encode("utf-8"))
for key, *_ in GROUPS:
    print(f"{key:7s} SB", " ".join(f(x) for x in res[key]["SB"]), "| SR", " ".join(f(x) for x in res[key]["SR"]))
