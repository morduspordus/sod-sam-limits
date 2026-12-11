"""SAM's probability maps on the high-resolution test sets (Dec 11b reviews, TPAMI W3): the outline comparison of
Table S56 with the fair comparators of Table 4 of the paper, SAM's most confident mask's probability map and the mean
of its three probability maps, each binarized at a threshold chosen on a selection set, against the SOD map at one
half and at its own selected threshold.

Step 1 (GPU) writes SAM's masks AND probabilities to a new directory sam_mask_zoom_p, so the cached sam_mask_zoom
masks behind Table S56 are never touched:
  python scripts/run_sam.py --sod-model birefnet --prompt mask_zoom --suffix _p --save-probs --datasets DIS-VD-1k ...
Step 2 (CPU) scores every image with review2._image (the same measures, thresholds and binarization as Table 4),
writing results/hr_pmean/<model>_<set>.pkl (never results/review2):
  python -I scripts/hr_pmean.py --run --sod-model birefnet --datasets DIS-VD-1k DIS-TE1-1k ... --workers 8
Step 3 (CPU) reports (results/hr_pmean/summary.json). Thresholds are chosen per map and measure on the selection
set of each model: DIS-VD-1k for BiRefNet and IS-Net (as their vote), and for PGNet the other test set
(HRSOD-TE <-> UHRSD-TE, as its vote). It also checks that SAM's most confident mask of the new run reproduces the
Table S56 values (results/review2/hr_summary.json) and gives a paired bootstrap (1000 resamples over images) of
SAM mean prob. (selected thr.) minus the SOD map at one half and at its selected threshold:
  python -I scripts/hr_pmean.py --report
"""
import argparse
import json
import pickle
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from tqdm import tqdm

import review2
from sodsam import data, metrics, pipeline

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "hr_pmean"
PROMPT = "mask_zoom_p"          # directory sam_mask_zoom_p (run_sam.py --prompt mask_zoom --suffix _p)
SEL = {"birefnet": {ds: "DIS-VD-1k" for ds in ("DIS-TE1-1k", "DIS-TE2-1k", "DIS-TE3-1k", "DIS-TE4-1k",
                                                "HRSOD-TE-1k", "UHRSD-TE-1k")},
       "isnet": {ds: "DIS-VD-1k" for ds in ("DIS-TE1-1k", "DIS-TE2-1k", "DIS-TE3-1k", "DIS-TE4-1k")},
       "pgnet": {"HRSOD-TE-1k": "UHRSD-TE-1k", "UHRSD-TE-1k": "HRSOD-TE-1k"}}
MAPS = ("sod", "sam_p1", "sam_pmean")
MEAS = ("tiou5", "bf")


def run(args):
    OUT.mkdir(parents=True, exist_ok=True)
    for ds in args.datasets:
        ids = data.list_ids(ds)
        if args.limit:
            ids = ids[:args.limit]
        d = data.run_dir(args.sod_model, ds, f"sam_{args.prompt}")
        miss = [i for i in ids if not (d / f"{i}_3_p.png").exists()]
        if miss:
            sys.exit(f"{args.sod_model} {ds}: {len(miss)} of {len(ids)} images have no probability maps in {d}")
        scores = pipeline.load_scores(args.sod_model, ds, args.prompt)
        with Pool(args.workers, initializer=review2._init, initargs=(scores,)) as pool:
            curves = pool.map(partial(review2._curve, sod_model=args.sod_model, ds=ds), ids, chunksize=8)
            thr = 255 - int(np.argmax(np.mean(curves, axis=0)))
            f = partial(review2._image, sod_model=args.sod_model, ds=ds, prompt=args.prompt, thr=thr, bench=True)
            recs = list(tqdm(pool.imap(f, ids, chunksize=4), total=len(ids), desc=f"{args.sod_model} {ds}"))
        for r in recs:                 # keep what the report needs (the pickles stay small)
            r.pop("oracle", None)
        tag = f"_lim{args.limit}" if args.limit else ""
        with open(OUT / f"{args.sod_model}_{ds}{tag}.pkl", "wb") as fh:
            pickle.dump({"thr": thr, "records": recs}, fh)
        print(f"{args.sod_model} {ds}: {len(recs)} images, SOD F^max threshold {thr}", flush=True)


def per_image(recs, k, t, q):
    return np.array([(r["bnd"][k][t] if t is not None else r["bnd"][k])[q] for r in recs if not r["gt_empty"]])


def report(args):
    old = json.loads((ROOT / "results" / "review2" / "hr_summary.json").read_text())
    load = lambda m, ds: pickle.load(open(OUT / f"{m}_{ds}.pkl", "rb"))
    rng = np.random.default_rng(0)
    out = {}
    for m, sets in SEL.items():
        for ds, sel in sets.items():
            s, t = load(m, sel)["records"], load(m, ds)
            test = t["records"]
            chosen = {k: {q: max(review2.THRESHOLDS, key=lambda th: per_image(s, k, th, q).mean()) for q in MEAS}
                      for k in MAPS}
            row = {"selection_set": sel, "thr": chosen, "n": int(sum(not r["gt_empty"] for r in test))}
            for q in MEAS:
                v = {"sod_half": per_image(test, "sod", 128, q), "sod_sel": per_image(test, "sod", chosen["sod"][q], q),
                     "sod_fmax": per_image(test, "sod", t["thr"], q),
                     "sam_conf": per_image(test, "sam_conf", None, q),
                     "sam_p1_sel": per_image(test, "sam_p1", chosen["sam_p1"][q], q),
                     "sam_pmean_sel": per_image(test, "sam_pmean", chosen["sam_pmean"][q], q)}
                row[q] = {k: float(x.mean()) for k, x in v.items()}
                n_img = len(v["sod_half"])
                idx = rng.integers(0, n_img, (1000, n_img))
                for ref in ("sod_half", "sod_sel"):
                    dlt = v["sam_pmean_sel"] - v[ref]
                    bs = dlt[idx].mean(1)
                    row[q][f"pmean-{ref}"] = [float(dlt.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            o = old[f"{m} {ds}"]
            row["check_vs_table_S56"] = {"sod_half": [row["tiou5"]["sod_half"] - o["sod5"][0], row["bf"]["sod_half"] - o["sod5"][1]],
                                         "sam_conf": [row["tiou5"]["sam_conf"] - o["sam"][0], row["bf"]["sam_conf"] - o["sam"][1]]}
            out[f"{m} {ds}"] = row
            print(f"{m:8s} {ds:12s} sel {sel:12s} | tIoU SOD@.5 {row['tiou5']['sod_half']:.3f} SODsel {row['tiou5']['sod_sel']:.3f} "
                  f"conf {row['tiou5']['sam_conf']:.3f} p1 {row['tiou5']['sam_p1_sel']:.3f} pmean {row['tiou5']['sam_pmean_sel']:.3f} "
                  f"| BF SOD@.5 {row['bf']['sod_half']:.3f} SODsel {row['bf']['sod_sel']:.3f} conf {row['bf']['sam_conf']:.3f} "
                  f"p1 {row['bf']['sam_p1_sel']:.3f} pmean {row['bf']['sam_pmean_sel']:.3f} | thr {chosen} "
                  f"| check {np.round(row['check_vs_table_S56']['sod_half'] + row['check_vs_table_S56']['sam_conf'], 4)}",
                  flush=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--sod-model")
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prompt", default=PROMPT, help="SAM run directory sam_<prompt> (smoke tests: another one)")
    ap.add_argument("--limit", type=int, default=0, help="first n images only (smoke test; _lim<n> pickles)")
    args = ap.parse_args()
    if args.run:
        run(args)
    if args.report:
        report(args)


if __name__ == "__main__":
    main()
