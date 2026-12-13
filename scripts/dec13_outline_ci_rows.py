"""Dec 13 reviews (TPAMI minor 8): rewrite the data rows of tables/suppl_outline_ci.tex from results/review2/outline_ci.json
with four-decimal bounds where three would print .000 (as Table S-bootstrap) and a star where the interval excludes
zero. The caption and header of the paper's file (edited by hand since review2_tables.py wrote it) are kept.

  python -I scripts/dec13_outline_ci_rows.py --paper <paper dir>
"""
import argparse
import json
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results" / "review2" / "outline_ci.json"
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
NAMES = ["samba", "selfreformer"]
PAIRS = ("pmean_tuned-sod_tuned", "pmean_tuned-sod_t128", "p1_tuned-sod_tuned")


def sg(x, nd=3):
    s = f"{abs(x):.{nd}f}"[1:]
    if set(s) <= {".", "0"}:
        return s
    return ("+" if x >= 0 else "$-$") + s


def bound(x):
    return sg(x, 4) if sg(x) == ".000" and abs(x) > 0 else sg(x)


def cell(v):
    star = "$^{*}$" if v["ci"][0] > 0 or v["ci"][1] < 0 else ""
    return f"{sg(v['mean'])}{star} [{bound(v['ci'][0])}, {bound(v['ci'][1])}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True)
    args = ap.parse_args()
    ci = json.loads(RES.read_text())
    p = Path(args.paper) / "tables" / "suppl_outline_ci.tex"
    lines = p.read_text(encoding="utf-8").split("\n")
    i0 = next(i for i, l in enumerate(lines) if l.startswith(r"\midrule"))
    i1 = next(i for i, l in enumerate(lines) if l.startswith(r"\botrule"))
    rows = []
    for j, d in enumerate(BENCH):
        for i, (k, mname) in enumerate((("tiou5", "tIoU"), ("bf", "BF"))):
            first = f"\\multirow{{2}}{{*}}{{{d}}}" if i == 0 else ""
            rows.append(f"{first} & {mname} & " + " & ".join(cell(ci[m][d][k][key]) for m in NAMES for key in PAIRS)
                        + r" \\")
        if j < len(BENCH) - 1:
            rows.append(r"\midrule")
    new = lines[:i0 + 1] + rows + lines[i1:]
    p.write_text("\n".join(new), encoding="utf-8", newline="\n")
    print("\n".join(rows[:6]))


if __name__ == "__main__":
    main()
