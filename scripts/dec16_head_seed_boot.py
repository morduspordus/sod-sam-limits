"""Dec 16 (CVIU reviews): the fusion head's F^max gain over the SOD map with the seed variance included.

The head's three training runs are output/<sod>_hz, _hz_s1, _hz_s2 (<ds>/sod/<id>.png), the runs whose mean F^max is
Table 1 (results/heads/<sod>_hz{,_s1,_s2}.json:test). Per image, the F curve of the SOD map and of each run
(metrics.f_curve, all images, an empty ground truth scoring a zero curve, as metrics.aggregate and Table 1).

Checks (assert 1e-6): the SOD map's F^max = results/eval_<sod>_final.json:datasets:<ds>:sod:Fmax and each run's F^max
= results/heads/<sod>_hz*.json:test:<ds>:Fmax; all five also = results/bootstrap/table1_marks.json:Fmax. Further, the
head-mean interval of table1_marks.json (its own index matrix, rng 0) is recomputed from these curves (1e-9).

Bootstraps over images, 2000 resamples, rng 0, as scripts/dec15_retune_eval.py (per replicate: an image resample,
then one run drawn at random): nested (gain of the drawn run), and on the same image resamples the first run only
and the three-run mean (for comparison with tables/bootstrap.tex).

  python -I scripts/dec16_head_seed_boot.py --models selfreformer samba --workers 12
"""
import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from sodsam import data, metrics

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "dec16_head_seed"
OUT_P2 = RES / "dec21_p2" / "head_seed"
RUNS = ("_hz", "_hz_s1", "_hz_s2")


# Dec 21 (CVIU review, major 1): --p2 does the same for the head trained on the box prompt's masks (results/dec20_p2/heads,
# output/<sod>_hzp2_s{0,1,2}). Each run must then reproduce its own json (1e-6); there is no table1_marks entry.
RUNS_P2 = ("_hzp2_s0", "_hzp2_s1", "_hzp2_s2")


def _curves(id_, ds, sod, runs=RUNS):
    g = data.load_gt(ds, id_)
    out = []
    for run in (sod,) + tuple(sod + r for r in runs):
        p = data.read_png(data.run_dir(run, ds, "sod") / f"{id_}.png")
        assert p.shape == g.shape, (run, ds, id_, p.shape, g.shape)
        out.append(metrics.f_curve(p, g))
    return np.stack(out).astype(np.float64)                    # (1 + 3) x 256


def fmax(c):
    return float(c.mean(0).max())


def pct(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def run(sod, ds, pool, b, p2=False):
    runs = RUNS_P2 if p2 else RUNS
    ids = data.list_ids(ds)
    C = np.stack(pool.map(partial(_curves, ds=ds, sod=sod, runs=runs), ids, chunksize=8))   # images x 4 x 256
    S, H = C[:, 0], C[:, 1:]
    n, K = len(ids), H.shape[1]
    f_sod = fmax(S)
    f_runs = [fmax(H[:, k]) for k in range(K)]

    # reproduction of the stored numbers behind Table 1 and tables/bootstrap.tex
    ev = json.loads((RES / f"eval_{sod}_final.json").read_text())["datasets"][ds]["sod"]["Fmax"]
    hdir = RES / "dec20_p2" / "heads" if p2 else RES / "heads"
    hs = [json.loads((hdir / f"{sod}{r}.json").read_text())["test"][ds] for r in runs]
    if p2:
        for r in runs:                                          # trained on the box prompt's masks
            assert json.loads((hdir / f"{sod}{r}.json").read_text())["args"]["prompt"] == "mask_zoom_logit_box", r
    assert all(h["n"] == n for h in hs), (n, [h["n"] for h in hs])
    checks = {"sod_vs_eval_final": f_sod - ev}
    for k in range(K):
        checks[f"run{k}_vs_heads_json"] = f_runs[k] - hs[k]["Fmax"]
    ci_mk = None
    if not p2:
        mk = json.loads((RES / "bootstrap" / "table1_marks.json").read_text())[sod][ds]
        assert mk["n"] == n, (n, mk["n"])
        checks["sod_vs_table1_marks"] = f_sod - mk["Fmax"]["sod"]
        for k in range(K):
            checks[f"run{k}_vs_table1_marks"] = f_runs[k] - mk["Fmax"][f"h{k}"]
    bad = {k: v for k, v in checks.items() if abs(v) > 1e-6}
    assert not bad, (sod, ds, "does not reproduce the stored F^max", bad)
    if not p2:
        rng = np.random.default_rng(0)                          # table1_marks.json's own interval (boot_table1.py)
        idx = rng.integers(0, n, size=(b, n))
        dh = np.array([H[i].mean(0).max(-1).mean() - S[i].mean(0).max() for i in idx])
        ci_mk = pct(dh)
        assert max(abs(ci_mk[0] - mk["headmean-sod"]["ci"][0]), abs(ci_mk[1] - mk["headmean-sod"]["ci"][1])) < 1e-9, \
            (sod, ds, "table1_marks interval not reproduced", ci_mk, mk["headmean-sod"]["ci"])
        del idx

    # nested bootstrap (scripts/dec15_retune_eval.py order: image resample, then a run)
    rng = np.random.default_rng(0)
    nested, first, mean3, drawn = [], [], [], []
    for _ in range(b):
        i = rng.integers(0, n, n)
        k = int(rng.integers(0, K))
        s = S[i].mean(0).max()
        f = H[i].mean(0).max(-1)                                # F^max of each run on this resample
        nested.append(f[k] - s)
        first.append(f[0] - s)
        mean3.append(f.mean() - s)
        drawn.append(k)
    nested, first, mean3 = map(np.array, (nested, first, mean3))
    gains = np.array(f_runs) - f_sod
    out = {"sod_model": sod, "dataset": ds, "n": n, "b": b, "rng": 0,
           "fmax_sod": f_sod, "fmax_runs": f_runs, "run_dirs": [f"output/{sod}{r}/{ds}/sod" for r in runs],
           "gain_runs": gains.tolist(), "gain_mean3": float(gains.mean()),
           "gain_runs_sd": float(gains.std(ddof=1)), "gain_runs_min": float(gains.min()),
           "gain_runs_max": float(gains.max()),
           "boot_nested": pct(nested), "nested_mean": float(nested.mean()), "nested_p_gt0": float((nested > 0).mean()),
           "boot_first_run": pct(first), "first_p_gt0": float((first > 0).mean()),
           "boot_mean3": pct(mean3), "mean3_p_gt0": float((mean3 > 0).mean()),
           "drawn_run_counts": np.bincount(drawn, minlength=K).tolist(),
           "checks": checks, "table1_marks_ci_recomputed": ci_mk}
    od = OUT_P2 if p2 else OUT
    od.mkdir(parents=True, exist_ok=True)
    (od / f"{sod}_{ds}.json").write_text(json.dumps(out, indent=1))
    print(f"{sod} {ds}: n={n} F^max SOD {f_sod:.6f} runs {' '.join(f'{x:.6f}' for x in f_runs)} | gains "
          f"{' '.join(f'{x:+.4f}' for x in gains)} mean {gains.mean():+.4f} | nested [{out['boot_nested'][0]:+.4f}, "
          f"{out['boot_nested'][1]:+.4f}] P(>0) {out['nested_p_gt0']:.3f} | first [{out['boot_first_run'][0]:+.4f}, "
          f"{out['boot_first_run'][1]:+.4f}] | mean3 [{out['boot_mean3'][0]:+.4f}, {out['boot_mean3'][1]:+.4f}] | "
          f"max check {max(abs(v) for v in checks.values()):.1e}", flush=True)
    return out


def num(x, d=3):
    s = f"{abs(x):.{d}f}".lstrip("0")
    if d == 3 and s == ".000" and x != 0:                       # bounds that would round to .000: four decimals
        s = f"{abs(x):.4f}".lstrip("0")
    sign = "$-$" if x < 0 and float(s) != 0 else "+"
    return sign + s


def table(res, models):
    names = {"selfreformer": "SelfReformer", "samba": "Samba"}
    L = [r"\begin{table}[t]",
         r"\caption{The fusion head's $\Fmax$ gain over the SOD map with the variation between its three training "
         r"seeds included. Nested paired bootstrap over images (2000 resamples): each replicate draws a resample of "
         r"the images and one of the three training runs at random, and recomputes both $\Fmax$ on that resample. "
         r"Mean: the gain of the three-run mean (Table~\ref{m-tab:main} of the paper). Runs: the gains of the three "
         r"runs. $P(>0)$: share of replicates with a positive gain. $^{*}$ marks an interval that excludes zero. "
         r"Bounds that would round to .000 are given with four decimals.}",
         r"\label{tab:suppl_head_seed}", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r"Benchmark & mean gain & runs 1 / 2 / 3 & nested 95\% interval & $P(>0)$ \\"]
    for j, m in enumerate(models):
        L.append(r"\midrule")
        L.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{names.get(m, m)}}}}} \\")
        for ds in data.EVAL_DATASETS:
            r = res[(m, ds)]
            lo, hi = r["boot_nested"]
            star = r"$^{*}$" if lo > 0 or hi < 0 else ""
            runs = " / ".join(num(g) for g in r["gain_runs"])
            L.append(f"{ds} & {num(r['gain_mean3'])} & {runs} & [{num(lo)}, {num(hi)}]{star} & "
                     f"{r['nested_p_gt0']:.3f} \\\\")
    L += [r"\botrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["selfreformer", "samba"])
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--p2", action="store_true", help="the heads trained on the box prompt's masks (Dec 21)")
    args = ap.parse_args()
    res = {}
    with Pool(args.workers) as pool:
        for m in args.models:
            for ds in data.EVAL_DATASETS:
                res[(m, ds)] = run(m, ds, pool, args.b, args.p2)
    od = OUT_P2 if args.p2 else OUT
    (od / "table.tex").write_text(table(res, args.models))
    print("wrote", od / "table.tex")


if __name__ == "__main__":
    main()
