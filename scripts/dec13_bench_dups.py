"""Dec 13 reviews (TPAMI minor 14): images that occur in two of the five benchmarks, by an exhaustive search (all
pairs, not only nearest neighbours as in duplicates.py), matched as in duplicates.py (32x32 gray thumbnails,
correlation >= 0.97, aspect ratio within 3%). For each pair, the IoU of the two benchmarks' masks. Then the main
results with and without the images that have a copy in another benchmark (removed from both benchmarks), as in
dutstr_dup_rescore.py: Fmax of the SOD map, SAM's most confident mask, the vote and the head (three-run mean).

  python -I scripts/dec13_bench_dups.py --workers 8
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from duplicates import _thumb, load_mask
from dutstr_dup_rescore import curve, methods
from sodsam import data

ROOT = Path(__file__).resolve().parents[1]
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    items = [(b, i) for b in BENCH for i in data.list_ids(b)]
    with Pool(args.workers) as pool:
        th = pool.map(_thumb, [data.image_path(b, i) for b, i in items], chunksize=64)
    X = np.stack([t[1] for t in th]).astype(np.float32)
    A = np.array([t[2] for t in th])
    ds = np.array([BENCH.index(b) for b, _ in items])
    pairs = []
    for s in range(0, len(X), 2048):
        c = X[s:s + 2048] @ X.T
        for a, b in zip(*np.nonzero(c >= 0.97)):
            a = a + s
            if a < b and ds[a] != ds[b] and abs(A[a] / A[b] - 1) <= 0.03:
                pairs.append((int(a), int(b), float(c[a - s, b])))
    rows = []
    for a, b, c in pairs:
        (da, ia), (db, ib) = items[a], items[b]
        ga, gb = load_mask(da, ia), load_mask(db, ib)
        shape = min(ga.shape, gb.shape, key=lambda s: s[0] * s[1])
        ga, gb = load_mask(da, ia, shape), load_mask(db, ib, shape)
        u = np.logical_or(ga, gb).sum()
        iou = float(np.logical_and(ga, gb).sum() / u) if u else 1.0
        rows.append({"a": [da, ia], "b": [db, ib], "corr": c, "mask_iou": iou})
        print(f"{da}/{ia} = {db}/{ib}  corr {c:.3f}  mask IoU {iou:.3f}", flush=True)
    drop = {b: sorted({r[k][1] for r in rows for k in ("a", "b") if r[k][0] == b}) for b in BENCH}
    print("images with a copy in another benchmark:", {b: len(v) for b, v in drop.items()}, flush=True)
    out = {"pairs": rows, "drop": drop, "rescore": {}}
    with Pool(args.workers) as pool:
        for sod in ("samba", "selfreformer"):
            for b in BENCH:
                if not drop[b]:
                    continue
                ids = data.list_ids(b)
                keep = np.array([i not in set(drop[b]) for i in ids])
                res = {}
                for name, (model, sub, suf) in methods(sod).items():
                    C = np.stack(pool.map(curve, [(b, i, model, sub, suf) for i in ids], chunksize=64))
                    res[name] = (float(C.mean(0).max()), float(C[keep].mean(0).max()))
                res["head"] = tuple(float(np.mean([res[f"head{k}"][j] for k in range(3)])) for j in range(2))
                r = {"n_removed": int((~keep).sum()), **res}
                out["rescore"][f"{sod}/{b}"] = r
                line = " ".join(f"{m} {r[m][0]:.4f}->{r[m][1]:.4f}" for m in ("sod", "sam", "vote", "head"))
                gains = " ".join(f"d{m} {(r[m][1] - r['sod'][1]) - (r[m][0] - r['sod'][0]):+.4f}"
                                 for m in ("sam", "vote", "head"))
                print(f"{sod:12s} {b:9s} -{r['n_removed']:2d}  {line} | gain change {gains}", flush=True)
    dst = ROOT / "results" / "review2" / "dec13_bench_dups.json"
    dst.write_text(json.dumps(out, indent=1))
    print("wrote", dst)


if __name__ == "__main__":
    main()
