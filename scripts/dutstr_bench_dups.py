"""The benchmark images that duplicate the 29 DUTS-TR images excluded from training (excluded_ids.json),
matched as in duplicates.py (32x32 gray thumbnails, correlation >= 0.97, aspect ratio within 3%).
Writes results/dec11/dutstr_bench_dups.json {benchmark: [ids]}.

  python scripts/dutstr_bench_dups.py --workers 8
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from duplicates import _thumb
from sodsam import data

BENCH = ["HKU-IS", "DUT-OMRON", "DUTS-TE"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    tr = json.loads((Path(data.__file__).parent / "excluded_ids.json").read_text())["DUTS-TR"]
    with Pool(args.workers) as pool:
        q = pool.map(_thumb, [data.image_path("DUTS-TR", i) for i in tr])
        out = {}
        for b in BENCH:
            ids = data.list_ids(b)
            th = pool.map(_thumb, [data.image_path(b, i) for i in ids], chunksize=64)
            X = np.stack([t[1] for t in th]); A = np.array([t[2] for t in th])
            hits = []
            for i, t in zip(tr, q):
                c = X @ t[1]
                ok = np.nonzero((c >= 0.97) & (np.abs(A / t[2] - 1) <= 0.03))[0]
                hits += [(i, ids[j], float(c[j])) for j in ok]
            out[b] = sorted({h[1] for h in hits})
            print(b, len(out[b]), "matches of", len({h[0] for h in hits}), "DUTS-TR images")
    dst = Path(__file__).resolve().parents[1] / "results" / "dec11" / "dutstr_bench_dups.json"
    dst.write_text(json.dumps(out, indent=1))
    print("wrote", dst, "total", sum(len(v) for v in out.values()))


if __name__ == "__main__":
    main()
