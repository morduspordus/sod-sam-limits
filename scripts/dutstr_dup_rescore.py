"""Main results with and without the 30 benchmark images that duplicate DUTS-TR training images
(results/dec11/dutstr_bench_dups.json). Fmax of the SOD map, SAM's most confident mask, the vote (gc_zoom)
and the head (three training runs, mean of their Fmax), on HKU-IS, DUT-OMRON and DUTS-TE.

  python scripts/dutstr_dup_rescore.py --workers 8
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from sodsam import data, metrics

ROOT = Path(__file__).resolve().parents[1]
BENCH = ["DUTS-TE", "DUT-OMRON", "HKU-IS"]


def methods(sod):
    head = f"{sod}_hz"
    return {"sod": (sod, "sod", ""), "sam": (sod, "sam_mask_zoom", "_1"), "vote": (sod, "gc_zoom", ""),
            "head0": (head, "sod", ""), "head1": (head + "_s1", "sod", ""), "head2": (head + "_s2", "sod", "")}


def curve(job):
    ds, id_, model, sub, suf = job
    p = data.run_dir(model, ds, sub) / f"{id_}{suf}.png"
    return metrics.f_curve(data.read_png(p), data.load_gt(ds, id_))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    dups = json.loads((ROOT / "results" / "dec11" / "dutstr_bench_dups.json").read_text())
    out = {}
    with Pool(args.workers) as pool:
        for sod in ("samba", "selfreformer"):
            for ds in BENCH:
                ids = data.list_ids(ds)
                keep = np.array([i not in set(dups.get(ds, [])) for i in ids])
                res = {}
                for name, (model, sub, suf) in methods(sod).items():
                    C = np.stack(pool.map(curve, [(ds, i, model, sub, suf) for i in ids], chunksize=64))
                    res[name] = (float(C.mean(0).max()), float(C[keep].mean(0).max()))
                res["head"] = tuple(float(np.mean([res[f"head{k}"][j] for k in range(3)])) for j in range(2))
                out[f"{sod}/{ds}"] = {"n_removed": int((~keep).sum()), **res}
                r = out[f"{sod}/{ds}"]
                line = " ".join(f"{m} {r[m][0]:.4f}->{r[m][1]:.4f}" for m in ("sod", "sam", "vote", "head"))
                gains = " ".join(f"d{m} {(r[m][1] - r['sod'][1]) - (r[m][0] - r['sod'][0]):+.4f}" for m in ("sam", "vote", "head"))
                print(f"{sod:12s} {ds:9s} -{r['n_removed']:2d}  {line} | gain change {gains}", flush=True)
    (ROOT / "results" / "dec11" / "dutstr_dup_rescore.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
