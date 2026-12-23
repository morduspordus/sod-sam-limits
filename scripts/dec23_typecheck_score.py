"""Dec 23: score the blind hand labels of results/dec23_typecheck/labels.csv against the hidden types (key.json).
Reports, among the panels typed "other object", the share labelled O (precision of the type for "a different object or
region"), B, S, and ?; and among the panels of the other types, the share labelled O (how often the type misses one).

  python -I scripts/dec23_typecheck_score.py
"""
import csv
import json
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "results" / "dec23_typecheck"


def main():
    key = json.loads((D / "key.json").read_text())["items"]
    labels = {r["item"]: r["label"].strip().upper() for r in csv.DictReader(open(D / "labels.csv", encoding="utf-8"))}
    assert set(labels) == set(key), "labels.csv and key.json list different panels"
    bad = [k for k, v in labels.items() if v not in ("S", "O", "B", "?", "")]
    assert not bad, f"invalid labels: {bad[:10]}"
    blank = sorted(k for k, v in labels.items() if v == "")
    print(f"{len(blank)} unlabelled panels skipped: {blank}")
    key = {k: v for k, v in key.items() if labels[k]}
    res = {}
    for grp, sel in (("other object", lambda t: t == "other object"), ("other types", lambda t: t != "other object")):
        ks = [k for k, v in key.items() if sel(v["type"])]
        res[grp] = {lab: sum(labels[k] == lab for k in ks) / len(ks) for lab in ("O", "B", "S", "?")} | {"n": len(ks)}
        print(grp, {k: (round(v, 3) if k != "n" else v) for k, v in res[grp].items()})
    by_type = {}
    for k, v in key.items():
        by_type.setdefault(v["type"], []).append(labels[k])
    res["by_type"] = {t: {lab: ls.count(lab) for lab in ("O", "B", "S", "?")} for t, ls in by_type.items()}
    print(res["by_type"])
    (D / "score.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
