"""Dec 23: tables/suppl_heldout.tex from results/dec23_heldout/heldout.json (gains over the SOD map; * where the paired
95% bootstrap interval excludes zero, nested over the three runs for the three-run rows).

  python -I scripts/dec23_heldout_table.py --paper <paper dir>
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DS = ["HRSOD-TE-1k", "UHRSD-TE-1k", "THUR15K"]   # Dec 25: THUR15K from heldout_thur.json
ROWS = {"samba": [("vote", "vote", "vote"), ("vote, box prompt", "vote_p2", "vote_p2"),
                  ("SAM's most confident mask", "conf", "conf"), ("\\quad box prompt", "conf_p2", "conf_p2"),
                  ("head (first run)", "head_0", "head_0"),
                  ("head, DUTS-TR (3 runs)", "oof_mean", "oof_nested"),
                  ("\\quad with SAM's embedding (3 runs)", "oofemb_mean", "oofemb_nested"),
                  ("adapted decoder, DUTS-TR (3 runs)", "dec_mean", "dec_nested"),
                  ("\\quad with LoRA (3 runs)", "lora_mean", "lora_nested"),
                  ("oracle", "oracle", None), ("oracle, box prompt", "oracle_p2", None)],
        "selfreformer": [("vote", "vote", "vote"), ("vote, box prompt", "vote_p2", "vote_p2"),
                         ("SAM's most confident mask", "conf", "conf"), ("\\quad box prompt", "conf_p2", "conf_p2"),
                         ("head (first run)", "head_0", "head_0"), ("oracle", "oracle", None),
                         ("oracle, box prompt", "oracle_p2", None)]}
NAMES = {"samba": "Samba", "selfreformer": "SelfReformer"}


def cell(rec, g, c):
    v = rec["gain"][g]
    s = ".000" if abs(v) < 0.0005 else f"{v:+.3f}".replace("+0.", "+.").replace("-0.", "$-$.")
    if c is not None:
        lo, hi = rec["gain_ci"][c]
        if lo > 0 or hi < 0:
            s += "$^{*}$"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True)
    args = ap.parse_args()
    res = json.loads((ROOT / "results" / "dec23_heldout" / "heldout.json").read_text())["models"]
    thur = json.loads((ROOT / "results" / "dec23_heldout" / "heldout_thur.json").read_text())["models"]
    for m in res:
        res[m]["THUR15K"] = thur[m]["THUR15K"]
    lines = []
    for m, rows in ROWS.items():
        lines.append(f"\\midrule\n\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{NAMES[m]}}}}} \\\\")
        lines.append("SOD map ($\\Fmax$) & " + " & ".join(f"{res[m][d]['Fmax']['sod']:.3f}".replace("0.", ".", 1)
                                                         for d in DS) + " \\\\")
        for label, g, c in rows:
            lines.append(f"{label} & " + " & ".join(cell(res[m][d], g, c) for d in DS) + " \\\\")
    cap = ("Three held-out benchmarks on which no design choice was made, HRSOD-TE (400 images) and UHRSD-TE (988 "
           "images), scaled to a longer side of 1024 pixels, and THUR15K (6233 images). The probes, heads, and adapted SAMs are those of the paper, "
           "run without any change (Sect.~\\ref{sec:suppl_heldout}). Gain in $\\Fmax$ over the SOD map, $^{*}$ where "
           "the paired 95\\% bootstrap interval over images excludes zero, nested over the three runs for the "
           "three-run rows (2000 resamples). The oracles have no interval.")
    tex = ("\\begin{table}[t]\n\\caption{" + cap + "}\n\\label{tab:suppl_heldout}\n\\centering\n\\footnotesize\n"
           "\\begin{tabular}{@{}lccc@{}}\n\\toprule\n & HRSOD-TE & UHRSD-TE & THUR15K \\\\\n" + "\n".join(lines) +
           "\n\\botrule\n\\end{tabular}\n\\end{table}\n")
    out = Path(args.paper) / "tables" / "suppl_heldout.tex"
    out.write_text(tex, encoding="utf-8")
    print(tex)


if __name__ == "__main__":
    main()
