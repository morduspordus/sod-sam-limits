"""Dec 29 (paper: "whether the adapted SAM needs SAM's encoder rather than DINOv2's stays open"): close the comparison of
SAM 2.1's image-encoder trunk with DINOv2's, eight runs per encoder, with a bootstrap of the run means.

Groups (soft maps of SAM 2.1's network adapted on DUTS-TR with the out-of-fold Samba maps, everything but the trunk new):
  dlora   DINOv2 ViT-L/14 + LoRA   seeds 0-2 jobs/dec26/dinolora.sbatch, seeds 3-7 jobs/dec29/encoder.sbatch
  strunk  SAM's Hiera-L + LoRA     seeds 0-2 jobs/dec27/samtrunk.sbatch, seeds 3-7 jobs/dec29/encoder.sbatch
Scoring exactly as scripts/dec26_rungs.py (whose curve code is imported): each run's validation threshold is the curve
index that maximizes the mean F over MSOD + MSRA-B1K pooled; "ftune" is the per-image F at that threshold (primary),
"fmax" the F^max of the set.

Interval: a two-level paired bootstrap, 2000 resamples (rng 0 per dataset). Each resample draws the images with
replacement (one draw shared by both groups, so the comparison is paired) and, within each group, its k runs with
replacement, and averages the drawn runs. The interval is thus for the difference of the k-run means. (dec26_rungs.py
draws a single run per group in each resample; its interval is that of one run against one run and does not narrow as
runs are added, which is why the paper's three-run comparison stayed open.)

Decision rule, fixed on Dec 29 2026 before any of the new runs had finished:
  D = (mean over strunk runs) - (mean over dlora runs) of F at validation thresholds, on each of the five benchmarks,
  two-sided bootstrap p, Holm-corrected over the five benchmarks.
  A  SAM's encoder better: Holm-significant D > 0 on at least three benchmarks and no Holm-significant D < 0.
  C  DINOv2's encoder better: Holm-significant D < 0 on at least three benchmarks and no Holm-significant D > 0.
  E  equivalent: neither A nor C, and the 90% interval of D within [-.005, +.005] on every benchmark.
  B  otherwise: still open.
Secondary, reported, not part of the rule: F^max, the three held-out sets, and the same analysis on seeds 0-2.

Checks (asserted unless --smoke): every run's F^max equals the value its training json stored (1e-3, as dec26_rungs),
and with --seeds 0 1 2 the group means of ftune and fmax equal those of rungs_dec27b.json (1e-9), which ties this code
to the paper's numbers.

  python scripts/dec24_thur_run.py scripts/dec29_encoder.py --seeds 0 1 2 --out results/dec29/encoder_s3.json
  python scripts/dec24_thur_run.py scripts/dec29_encoder.py --seeds 0 1 2 3 4 5 6 7 --out results/dec29/encoder_s8.json
"""
import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from sodsam import data, metrics
from dec26_rungs import _curves, has_maps, holm, pval, stored_fmax

ROOT = Path(__file__).resolve().parents[1]
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
HELD = ["HRSOD-TE-1k", "UHRSD-TE-1k", "THUR15K"]
VAL = ["MSOD", "MSRA-B1K"]
PREFIX = {"dlora": "samba_oof_dlora_s", "strunk": "samba_oof_strunk_s"}
MARGIN = 0.005


def verdict(rec):
    """The fixed rule on the five benchmarks' ftune entries of rec (rec[ds]["ftune"]["strunk-dlora"])."""
    e = [rec[ds]["ftune"]["strunk-dlora"] for ds in BENCH]
    pos = sum(1 for v in e if v["p_holm"] < .05 and v["mean"] > 0)
    neg = sum(1 for v in e if v["p_holm"] < .05 and v["mean"] < 0)
    if pos >= 3 and neg == 0:
        return "A", pos, neg
    if neg >= 3 and pos == 0:
        return "C", pos, neg
    if all(-MARGIN <= v["ci90"][0] and v["ci90"][1] <= MARGIN for v in e):
        return "E", pos, neg
    return "B", pos, neg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--smoke", type=int, default=0, help="first N images per set; no checks")
    ap.add_argument("--ref", default=str(ROOT / "results" / "dec26_rungs" / "rungs_dec27b.json"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    lim = (lambda ids: ids[:args.smoke]) if args.smoke else (lambda ids: ids)
    groups = {g: [f"{p}{s}" for s in args.seeds] for g, p in PREFIX.items()}
    names = [(g, j) for g in groups for j in range(len(groups[g]))]
    res = {"seeds": args.seeds, "b": args.b, "smoke": args.smoke, "groups": groups, "rule": __doc__.split(
        "Decision rule")[1].split("Secondary")[0].strip(), "datasets": {}, "checks": []}
    for g, tags in groups.items():
        for t in tags:
            for ds in VAL + BENCH + HELD:
                assert has_maps(t, ds), ("missing maps", t, ds)
    with Pool(args.workers) as pool:
        thr = {}
        for g, j in names:
            t = groups[g][j]
            cur = [np.stack(pool.map(partial(_curves, ds=ds, cols=[("run", t)], scores=None), lim(data.list_ids(ds)),
                                     chunksize=16))[:, 0] for ds in VAL]
            thr[(g, j)] = int(np.argmax(np.concatenate(cur).mean(0)))
        res["thresholds"] = {groups[g][j]: 255 - i for (g, j), i in thr.items()}
        print("thresholds (0..255):", json.dumps(res["thresholds"]), flush=True)
        ref = json.loads(Path(args.ref).read_text())["datasets"] if not args.smoke else None
        for ds in BENCH + HELD:
            ids = lim(data.list_ids(ds))
            n = len(ids)
            C = np.stack(pool.map(partial(_curves, ds=ds, cols=[("run", groups[g][j]) for g, j in names], scores=None),
                                  ids, chunksize=4))                                       # n x K x 256
            K = len(names)
            col = {nm: i for i, nm in enumerate(names)}
            Fm = C.mean(0).max(-1)                                                          # per run
            tk = np.array([thr[nm] for nm in names])
            V = C[np.arange(n)[:, None], np.arange(K)[None], tk[None]]                     # n x K, F at val. thr.
            if not args.smoke:
                for g, j in names:
                    want, src = stored_fmax(groups[g][j], ds)
                    assert want is not None, ("no stored F^max", groups[g][j], ds)
                    assert abs(Fm[col[(g, j)]] - want) < 1e-3, (ds, groups[g][j], Fm[col[(g, j)]], want, src)
                    res["checks"].append(f"{ds} {groups[g][j]} F^max as stored")
            idx = {g: np.array([col[(g, j)] for j in range(len(groups[g]))]) for g in groups}
            rec = {"n": n, "per_run": {"ftune": {groups[g][j]: float(V[:, col[(g, j)]].mean()) for g, j in names},
                                       "fmax": {groups[g][j]: float(Fm[col[(g, j)]]) for g, j in names}}}
            rng = np.random.default_rng(0)
            W = [np.bincount(rng.integers(0, n, size=n), minlength=n) / n for _ in range(args.b)]
            R = [{g: idx[g][rng.integers(0, len(idx[g]), size=len(idx[g]))] for g in groups} for _ in range(args.b)]
            for meas in ("ftune", "fmax"):
                per = V.mean(0) if meas == "ftune" else Fm
                means = {g: float(per[idx[g]].mean()) for g in groups}
                d = []
                for w, r in zip(W, R):
                    pr = w @ V if meas == "ftune" else np.tensordot(w, C, axes=(0, 0)).max(-1)
                    d.append(pr[r["strunk"]].mean() - pr[r["dlora"]].mean())
                d = np.array(d)
                lo, hi = np.percentile(d, [2.5, 97.5])
                lo90, hi90 = np.percentile(d, [5, 95])
                rec[meas] = {"means": means, "strunk-dlora": {
                    "mean": means["strunk"] - means["dlora"], "ci": [float(lo), float(hi)],
                    "ci90": [float(lo90), float(hi90)], "p": float(pval(d)),
                    "run_sd": {g: float(per[idx[g]].std(ddof=1)) if len(idx[g]) > 1 else None for g in groups}}}
                if ref is not None and sorted(args.seeds) == [0, 1, 2]:
                    for g in groups:
                        want = ref[ds][meas]["means"][g]
                        assert abs(means[g] - want) < 1e-9, (ds, meas, g, means[g], want)
                        res["checks"].append(f"{ds} {meas} {g} mean as rungs_dec27b")
                v = rec[meas]["strunk-dlora"]
                print(f"{ds} {meas} strunk {means['strunk']:.4f} dlora {means['dlora']:.4f} D {v['mean']:+.4f} "
                      f"[{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] p {v['p']:.4f}", flush=True)
            res["datasets"][ds] = rec
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(res, indent=1))
    for meas in ("ftune", "fmax"):
        for family in (BENCH, HELD):
            adj = holm(np.array([res["datasets"][ds][meas]["strunk-dlora"]["p"] for ds in family]))
            for ds, a in zip(family, adj):
                res["datasets"][ds][meas]["strunk-dlora"]["p_holm"] = float(a)
    v, pos, neg = verdict(res["datasets"])
    res["verdict"] = {"code": v, "n_sig_pos": pos, "n_sig_neg": neg,
                      "meaning": {"A": "SAM's encoder better", "C": "DINOv2's encoder better", "E": "equivalent",
                                  "B": "still open"}[v]}
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("VERDICT", json.dumps(res["verdict"]), flush=True)
    print(f"ENCODER_DONE checks {len(res['checks'])}", flush=True)


if __name__ == "__main__":
    main()
