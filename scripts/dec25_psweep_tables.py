"""Dec 25: fold the prompt sweep (four encodings retuned with the paper's search on all 5167 tuning images) into
tables/suppl_prompt.tex, tables/suppl_promptsel.tex and tables/variants.tex. Checks every anchor before writing."""
import json, sys
from pathlib import Path

PAPER = Path(r"C:\Users\oveksler\Home\Papers\CVIU2027")
RES = Path(r"C:\Users\oveksler\Home\Projects\VS\sod_sam\results")
DS = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]

b = json.load(open(RES / "dec25_bench_checks" / "bench_checks.json"))["datasets"]
sod = {d: b[d]["Fmax"][0] for d in DS}
ours = {d: b[d]["Fmax"][1] for d in DS}
vote, tune = {}, {}
for P in ["binary", "logit", "signed", "pts"]:
    j = json.load(open(RES / "dec25_prompt" / f"psweep_mask_zoom_{P}.json"))
    vote[P] = {d: sod[d] + j["v-sod/" + d]["F_diff"] for d in DS}
    for d in DS:
        assert abs(vote[P][d] - ours[d] - j["v-p/" + d]["F_diff"]) < 1e-9, (P, d)
    t = json.load(open(RES / "dec25_prompt" / f"samba_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_{P}_linear_paper_binary_all.json"))
    assert t["prompt"] == f"mask_zoom_{P}" and t["tune"]["n"] == 5167, t["prompt"]
    tune[P] = t["tune"]["Fmax"]
OURS_TUNE = 0.9295682005885216          # code_dec9 tune2 json of the paper's vote (mask_zoom)
assert max(tune.values()) == tune["logit"] and tune["logit"] > OURS_TUNE
r3 = lambda x: f"{x:.3f}"[1:]
print({P: round(v, 5) for P, v in tune.items()}, "ours", round(OURS_TUNE, 5))
for P in vote:
    print(P, " ".join(f"{vote[P][d]:.5f}" for d in DS))
print("ours", " ".join(f"{ours[d]:.5f}" for d in DS))


def load(p):
    raw = p.read_bytes().decode("utf-8")
    nl = "\r\n" if "\r\n" in raw else "\n"
    return raw, nl


def rep(text, old, new, path):
    assert text.count(old) == 1, (path, old[:80], text.count(old))
    return text.replace(old, new)


out = {}
# --- suppl_prompt.tex: a third row per Samba encoding, the vote with the paper's search on all 5167 images
p = PAPER / "tables" / "suppl_prompt.tex"
t, nl = load(p)
row = lambda v: " &  & Vote, 5167 tuning images & " + " & ".join(r3(v[d]) for d in DS) + r" \\"
t = rep(t, r"\multirow{10}{*}{Samba}", r"\multirow{15}{*}{Samba}", p)
for enc, key, label in [("ours", None, r"Soft (paper's encoding): $0, \dots, 255$"), ("binary", "binary", r"Binary: $\pm 10$"),
                        ("logit", "logit", r"Logit: $2 L(s)$"), ("signed", "signed", r"Signed: $10 (2s - 1)$"),
                        ("pts", "pts", r"Soft + 2 points")]:
    v = ours if key is None else vote[key]
    lab = r"\multirow{2}{*}{" + label + "}"
    i = t.index(r"\multirow{15}{*}{Samba}")
    j = t.index(lab, i)
    t = t[:j] + r"\multirow{3}{*}{" + label + "}" + t[j + len(lab):]
    k = t.index(" &  & Vote & ", j)                      # the existing 1217-image vote row of this encoding
    e = t.index(nl, k)
    t = t[:e] + nl + row(v) + t[e:]
old_cap = r"so the Soft rows differ from Table~\ref{m-tab:main} of the paper by up to .003)."
t = rep(t, old_cap, old_cap + r" For Samba, the third row of each encoding is the vote tuned with the paper's search on all 5167 tuning images, so its Soft row is the paper's vote (Sect.~\ref{sec:suppl_promptsel}).", p)
out[p] = (t, nl)

# --- suppl_promptsel.tex: the four retuned encodings in the Samba vote block; the logit encoding is the choice
p = PAPER / "tables" / "suppl_promptsel.tex"
t, nl = load(p)
t = rep(t, r"\textbf{vote, zoom-in (ours)} & .9296 &", r"vote, zoom-in (ours) & .9296 &", p)
anchor = r"vote, box prompt & .9285 &  & & & & \\"
new = [rf"vote, zoom-in, $\pm 10$ & {tune['binary']:.4f}"[0:0] + r"vote, zoom-in, $\pm 10$ & " + f"{tune['binary']:.4f}"[1:] + r" &  & & & & \\",
       r"\textbf{vote, zoom-in, logit $2 L(s)$} & " + f"{tune['logit']:.4f}"[1:] + r" &  & & & & \\",
       r"vote, zoom-in, signed & " + f"{tune['signed']:.4f}"[1:] + r" &  & & & & \\",
       r"vote, zoom-in, soft + 2 points & " + f"{tune['pts']:.4f}"[1:] + r" &  & & & & \\"]
t = rep(t, anchor, anchor + nl + nl.join(new), p)
oc = r"The choice is in bold."
t = rep(t, oc, oc + rf" For Samba, the logit encoding beats our prompt by .00005 before rounding (.{round(tune['logit'] * 1e5):05d} against .{round(OURS_TUNE * 1e5):05d}). The four zoom-in encodings below the box prompt were tuned after the design was fixed, and their benchmark results are in Table~\ref{{tab:suppl_prompt}}.", p)
out[p] = (t, nl)

# --- variants.tex: the Samba prompt group grows by the four retuned votes (vs. our vote); recompute its maxima
p = PAPER / "tables" / "variants.tex"
t, nl = load(p)
old_row = r"Prompt, SAM (9), vs.\ our prompt, SAM~2.1 (\ref{sec:suppl_variants}, \ref{sec:suppl_boxprompt}) & $+$.001 & $+$.001 & $+$.002 & $+$.001 & $+$.001 & "
old_max = [0.001, 0.001, 0.002, 0.001, 0.001]
new_max = []
for i, d in enumerate(DS):
    m = max(round(vote[P][d], 3) - round(ours[d], 3) for P in vote)
    new_max.append(max(old_max[i], round(m, 3)))
fmt = lambda x: "$+$" + f"{x:.3f}"[1:] if x > 0 else (".000" if x == 0 else "$-$" + f"{-x:.3f}"[1:])
new_row = r"Prompt, SAM (9/13), vs.\ our prompt, SAM~2.1 (\ref{sec:suppl_variants}, \ref{sec:suppl_boxprompt}, \ref{sec:suppl_promptsel}) & " + " & ".join(fmt(x) for x in new_max) + " & "
print("variants Samba prompt maxima", old_max, "->", new_max)
t = rep(t, old_row, new_row, p)
oc = r"Plain prompt, ten variants for SelfReformer, twelve for Samba.}"
t = rep(t, oc, r"Prompt, nine variants for SelfReformer, thirteen for Samba, four of them the encodings retuned on all tuning images (Table~\ref{tab:suppl_prompt}). Plain prompt, ten variants for SelfReformer, twelve for Samba.}", p)
out[p] = (t, nl)

if "--write" in sys.argv:
    for p, (t, nl) in out.items():
        p.write_bytes(t.encode("utf-8"))
    print("WROTE", [p.name for p in out])
else:
    print("DRY RUN ok")
