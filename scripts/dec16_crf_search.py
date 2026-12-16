"""Dec 16 (CVIU review): the dense CRF baseline tuned with the vote's search budget.

Table 1's dense CRF rows come from scripts/tune_crf.py (a grid of 36 bilateral settings plus the DSS defaults,
F^max of the CRF map over the 5167 tuning images MSOD + MSRA-B1K + MSRA-B4K) and fuse_eval.py --methods sod_crf
(sodsam/dense_crf.py on the SOD map). This script keeps that CRF call, unary and scoring, and replaces only the
search by the vote's (tune2.py): uniform random settings in the initial ranges, then rounds that sample in a range
shrunk by 0.3 around the best, 300 + 80 + 80 = 460 settings, seed 0. The old grid's best setting and the DSS
defaults are the first two of the 300 (as tune2 --init), so the search cannot end below the grid.

  check   reproduce Table 1 with the old tuned setting: its tuning F and its benchmark F^max, asserted within .001
  search  the random search (resumable: every finished setting is appended to <sod>_search_log.jsonl)
  eval    benchmark F^max of the SOD map, the vote (gc_zoom), the old and the new dense CRF, and paired bootstrap
          intervals over images (2000 resamples, rng 0, as boot_table1.py / bootstrap_ci.py)

  python -I scripts/dec16_crf_search.py check  --models selfreformer samba --workers 32
  python -I scripts/dec16_crf_search.py search --sod-model samba --workers 64
  python -I scripts/dec16_crf_search.py eval   --sod-model samba --workers 64
Outputs (JSON only, no CRF maps) in results/dec16_crf/.
"""
import argparse
import json
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from sodsam import data, metrics
from sodsam.dense_crf import dense_crf

OUT = Path(__file__).resolve().parents[1] / "results" / "dec16_crf"
TUNE = data.TUNE_DATASETS_ALL                       # MSOD, MSRA-B1K, MSRA-B4K (5167 images)

# Old tuned settings (results/crf_params_<sod>_MSOD+MSRA-B1K+MSRA-B4K.json) with their tuning F, and the Table 1
# F^max of SOD and SOD + dense CRF (results/eval_crf_<sod>.json, fuse_eval.py --methods sod sod_crf).
OLD = {
    "selfreformer": {
        "params": {"sxy_b": 30, "srgb": 13, "compat_b": 3, "compat_g": 3}, "tune_F": 0.9155424351488347,
        "sod": {"DUTS-TE": 0.9027455657953493, "ECSSD": 0.9426306451084825, "DUT-OMRON": 0.8070162933757078,
                "PASCAL-S": 0.8793539809077773, "HKU-IS": 0.9361038456039178},
        "crf": {"DUTS-TE": 0.903580126327053, "ECSSD": 0.9470953727013685, "DUT-OMRON": 0.8099283576877708,
                "PASCAL-S": 0.8801276548324539, "HKU-IS": 0.9402309349063807}},
    "samba": {
        "params": {"sxy_b": 50, "srgb": 13, "compat_b": 3, "compat_g": 3}, "tune_F": 0.9272904294946879,
        "sod": {"DUTS-TE": 0.9312541878930554, "ECSSD": 0.9650848863623969, "DUT-OMRON": 0.8623071236152392,
                "PASCAL-S": 0.894021591319582, "HKU-IS": 0.9519835767448848},
        "crf": {"DUTS-TE": 0.9299161740689255, "ECSSD": 0.9657318016631363, "DUT-OMRON": 0.8606478104074087,
                "PASCAL-S": 0.8937031468436806, "HKU-IS": 0.9538235279407516}},
}
DSS = {"sxy_g": 3, "compat_g": 3, "sxy_b": 60, "srgb": 5, "compat_b": 5, "n_iter": 5}   # dense_crf defaults

# Search ranges. They contain the old grid (sxy_b 30-80, srgb 3-13, compat_b 3-10, compat_g 3, sxy_g 3, 5 iterations)
# and the DSS settings; a compat of 0 switches that kernel off. n_iter is searched as a real in [0.5, 10.5] and
# rounded, so every integer 1..10 has the same share.
RANGES = {"sxy_b": (5.0, 150.0), "srgb": (1.0, 30.0), "compat_b": (0.0, 15.0),
          "sxy_g": (0.5, 10.0), "compat_g": (0.0, 10.0), "n_iter": (0.5, 10.5)}
KEYS = list(RANGES)


def to_kw(v):
    kw = {k: float(x) for k, x in zip(KEYS, v)}
    kw["n_iter"] = int(np.clip(np.round(kw["n_iter"]), 1, 10))
    return kw


def to_vec(kw):
    full = {**DSS, **kw}
    return np.array([float(full[k]) for k in KEYS])


# ---------------------------------------------------------------- tuning-set scoring (search, check)

INPUTS = []      # (img, sod, gt) of the tuning images with a non-empty GT; set in the parent, shared by fork


def load_tuning(sod_model):
    out = []
    for ds in TUNE:
        for i in data.list_ids(ds):
            gt = data.load_gt(ds, i)
            if gt.any():                              # tune_crf._score skips empty GTs
                out.append((data.load_image(ds, i), data.read_png(data.run_dir(sod_model, ds, "sod") / f"{i}.png"), gt))
    return out


def _chunk_sum(task):
    key, kw, lo, hi = task
    s = np.zeros(256)
    for img, sod, gt in INPUTS[lo:hi]:
        s += metrics.f_curve(dense_crf(img, sod, **kw), gt)
    return key, s, hi - lo


def score_many(pool, kws, n_chunks):
    """F of every setting in kws on INPUTS (max of the mean F curve, as tune_crf._score); yields (index, F)
    as each setting finishes."""
    edges = np.linspace(0, len(INPUTS), n_chunks + 1).astype(int)
    tasks = [(j, kw, int(a), int(b)) for j, kw in enumerate(kws) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    acc, cnt, left = {}, {}, {}
    for j, _, _, _ in tasks:
        left[j] = left.get(j, 0) + 1
    for j, s, n in pool.imap_unordered(_chunk_sum, tasks, chunksize=1):
        acc[j] = acc.get(j, 0) + s
        cnt[j] = cnt.get(j, 0) + n
        left[j] -= 1
        if left[j] == 0:
            yield j, float((acc.pop(j) / cnt.pop(j)).max())


# ---------------------------------------------------------------- per-image benchmark curves (check, eval)

def _bench_curves(id_, ds, sod_model, kws, vote):
    gt = data.load_gt(ds, id_)
    img = data.load_image(ds, id_)
    sod = data.read_png(data.run_dir(sod_model, ds, "sod") / f"{id_}.png")
    out = {"sod": metrics.f_curve(sod, gt)}
    for name, kw in kws.items():
        out[name] = metrics.f_curve(dense_crf(img, sod, **kw), gt)
    if vote:
        v = data.read_png(data.run_dir(sod_model, ds, "gc_zoom") / f"{id_}.png")
        assert v.shape == gt.shape, (sod_model, ds, id_)
        out["vote"] = metrics.f_curve(v, gt)
    return out


def bench(pool, sod_model, ds, kws, vote):
    ids = data.list_ids(ds)
    cs = list(pool.imap(partial(_bench_curves, ds=ds, sod_model=sod_model, kws=kws, vote=vote), ids, chunksize=4))
    return {k: np.stack([c[k] for c in cs]).astype(np.float64) for k in cs[0]}


def stamp():
    return time.strftime("%H:%M UTC", time.gmtime())


# ---------------------------------------------------------------- commands

def cmd_check(args):
    global INPUTS
    res = {}
    for sod in args.models:
        old = OLD[sod]
        INPUTS = load_tuning(sod)
        with Pool(args.workers) as pool:
            f_tune = dict(score_many(pool, [old["params"]], args.workers))[0]
            r = {"params": old["params"], "n_tune": len(INPUTS),
                 "tune_F": f_tune, "tune_F_expected": old["tune_F"], "datasets": {}}
            print(f"{sod} tune n={len(INPUTS)} F={f_tune:.6f} (expected {old['tune_F']:.6f}) {stamp()}", flush=True)
            for ds in data.EVAL_DATASETS:
                C = bench(pool, sod, ds, {"crf_old": old["params"]}, vote=False)
                F = {k: float(c.mean(0).max()) for k, c in C.items()}
                r["datasets"][ds] = {"n": len(C["sod"]), "sod": F["sod"], "crf_old": F["crf_old"],
                                     "sod_expected": old["sod"][ds], "crf_expected": old["crf"][ds]}
                print(f"{sod} {ds} n={len(C['sod'])} sod F={F['sod']:.6f} (table {old['sod'][ds]:.6f}) "
                      f"crf F={F['crf_old']:.6f} (table {old['crf'][ds]:.6f}) {stamp()}", flush=True)
        INPUTS = []
        res[sod] = r
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check_old.json").write_text(json.dumps(res, indent=1))
    bad = [(s, "tune") for s, r in res.items() if abs(r["tune_F"] - r["tune_F_expected"]) >= 1e-3]
    bad += [(s, ds, k) for s, r in res.items() for ds, d in r["datasets"].items()
            for k, e in (("sod", "sod_expected"), ("crf_old", "crf_expected")) if abs(d[k] - d[e]) >= 1e-3]
    if bad:
        sys.exit(f"CHECK_FAILED {bad}")
    dev = max(max(abs(d["crf_old"] - d["crf_expected"]), abs(d["sod"] - d["sod_expected"]))
              for r in res.values() for d in r["datasets"].values())
    print(f"CHECK_OK max benchmark deviation {dev:.2e}", flush=True)


def cmd_search(args):
    global INPUTS
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / f"{args.sod_model}_search_log.jsonl"
    done = {}                                          # (round, index) -> F, from an earlier (preempted) run
    if log_path.exists():
        good = []
        for line in log_path.read_text().splitlines():
            try:                                       # a line cut by a preemption is dropped
                d = json.loads(line)
                done[(d["round"], d["i"])] = d["F"]
                good.append(line)
            except (json.JSONDecodeError, KeyError):
                pass
        log_path.write_text("".join(g + "\n" for g in good))
    print(f"{args.sod_model}: {len(done)} settings already in {log_path.name} {stamp()}", flush=True)
    INPUTS = load_tuning(args.sod_model)
    print(f"{len(INPUTS)} tuning images loaded {stamp()}", flush=True)

    lo0 = np.array([RANGES[k][0] for k in KEYS])
    hi0 = np.array([RANGES[k][1] for k in KEYS])
    lo, hi = lo0.copy(), hi0.copy()
    init_v = [np.clip(to_vec(OLD[args.sod_model]["params"]), lo0, hi0), np.clip(to_vec({}), lo0, hi0)]
    rng = np.random.default_rng(args.seed)
    best_v, best_f, best_kw = None, -1.0, None
    by_kw = {}                                         # setting -> F (the best is re-drawn as cand[0] of a round)
    trace, t0 = [], time.time()
    with Pool(args.workers) as pool, log_path.open("a") as log:
        for rnd in range(args.rounds + 1):
            n = args.n_random if rnd == 0 else args.n_refine
            cand = lo + (hi - lo) * rng.random((n, len(KEYS)))      # as tune2.run_rounds
            if best_v is not None:
                cand[0] = best_v
            else:
                cand[:len(init_v)] = init_v
            kws = [to_kw(v) for v in cand]
            F = [None] * n
            for i, kw in enumerate(kws):
                key = json.dumps(kw, sort_keys=True)
                if (rnd, i) in done:
                    F[i] = done[(rnd, i)]
                elif key in by_kw:
                    F[i] = by_kw[key]
            todo = [i for i in range(n) if F[i] is None]
            for j, f in score_many(pool, [kws[i] for i in todo], args.chunks):
                i = todo[j]
                F[i] = f
                log.write(json.dumps({"round": rnd, "i": i, "F": f, **kws[i]}) + "\n")
                log.flush()
            for i, (v, kw, f) in enumerate(zip(cand, kws, F)):
                by_kw[json.dumps(kw, sort_keys=True)] = f
                trace.append({"round": rnd, "i": i, "F": f, **kw})
                if f > best_f:
                    best_v, best_f, best_kw = v, f, kw
            width = (hi - lo) * args.shrink
            lo, hi = np.maximum(best_v - width / 2, lo0), np.minimum(best_v + width / 2, hi0)
            print(f"round {rnd}: {n} settings ({len(todo)} computed), best F={best_f:.5f} {best_kw} {stamp()}",
                  flush=True)
            print("  next range " + " ".join(f"{k}=[{a:.2f},{b:.2f}]" for k, a, b in zip(KEYS, lo, hi)), flush=True)
    top = sorted(trace, key=lambda d: -d["F"])[:10]
    out = {"sod_model": args.sod_model, "datasets": TUNE, "n_tune": len(INPUTS), "ranges": RANGES,
           "search": {"n_random": args.n_random, "rounds": args.rounds, "n_refine": args.n_refine,
                      "shrink": args.shrink, "seed": args.seed, "init": ["old grid best", "DSS defaults"],
                      "n_settings": len(trace), "n_distinct": len(by_kw)},
           "best_F": best_f, "crf_params": best_kw,
           "old_params": OLD[args.sod_model]["params"], "old_F": trace[0]["F"], "dss_F": trace[1]["F"],
           "top10": top, "seconds_this_run": time.time() - t0}
    (OUT / f"{args.sod_model}_search.json").write_text(json.dumps(out, indent=1))
    print(f"SEARCH_DONE {args.sod_model} best F={best_f:.5f} {best_kw} | old grid F={trace[0]['F']:.5f} "
          f"DSS F={trace[1]['F']:.5f} {stamp()}", flush=True)


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def cmd_eval(args):
    s = json.loads((OUT / f"{args.sod_model}_search.json").read_text())
    kws = {"crf_old": OLD[args.sod_model]["params"], "crf_new": s["crf_params"]}
    pairs = {"crf_new-sod": ("crf_new", "sod"), "vote-crf_new": ("vote", "crf_new"),
             "crf_new-crf_old": ("crf_new", "crf_old"), "crf_old-sod": ("crf_old", "sod"), "vote-sod": ("vote", "sod")}
    res = {"sod_model": args.sod_model, "crf_params_new": kws["crf_new"], "crf_params_old": kws["crf_old"],
           "tune_F_new": s["best_F"], "tune_F_old": s["old_F"], "bootstrap": {"B": args.b, "rng": 0}, "datasets": {}}
    with Pool(args.workers) as pool:
        for ds in data.EVAL_DATASETS:
            C = bench(pool, args.sod_model, ds, kws, vote=True)
            n = len(C["sod"])
            F = {k: float(c.mean(0).max()) for k, c in C.items()}
            rng = np.random.default_rng(0)
            idx = rng.integers(0, n, size=(args.b, n))
            B = {k: np.array([C[k][i].mean(0).max() for i in idx]) for k in C}
            R = {"n": n, "Fmax": F}
            for name, (a, b) in pairs.items():
                R[name] = {"diff": F[a] - F[b], "ci": ci(B[a] - B[b])}
            R["crf_old_table_check"] = F["crf_old"] - OLD[args.sod_model]["crf"][ds]
            res["datasets"][ds] = R
            print(f"{args.sod_model} {ds} n={n} " + " ".join(f"{k}={v:.4f}" for k, v in F.items()) + " | "
                  + " ".join(f"{p}={R[p]['diff']:+.4f}[{R[p]['ci'][0]:+.4f},{R[p]['ci'][1]:+.4f}]"
                             for p in ("crf_new-sod", "vote-crf_new", "crf_new-crf_old")) + f" {stamp()}", flush=True)
    (OUT / f"{args.sod_model}_eval.json").write_text(json.dumps(res, indent=1))
    print(f"EVAL_DONE {args.sod_model} {stamp()}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--models", nargs="+", default=["selfreformer", "samba"])
    c.add_argument("--workers", type=int, default=16)
    s = sub.add_parser("search")
    s.add_argument("--sod-model", required=True, choices=list(OLD))
    s.add_argument("--n-random", type=int, default=300)
    s.add_argument("--rounds", type=int, default=2)
    s.add_argument("--n-refine", type=int, default=80)
    s.add_argument("--shrink", type=float, default=0.3)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--chunks", type=int, default=16, help="image chunks per setting (parallel tasks)")
    s.add_argument("--workers", type=int, default=16)
    e = sub.add_parser("eval")
    e.add_argument("--sod-model", required=True, choices=list(OLD))
    e.add_argument("--b", type=int, default=2000)
    e.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    {"check": cmd_check, "search": cmd_search, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
