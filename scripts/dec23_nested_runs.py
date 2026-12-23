"""Dec 23 (review i, major 1): the DUTS-TR heads (the strongest frozen-SAM probes) with their run-to-run variation.

For one SOD model and three training runs of a head (output/<run>/<ds>/sod), per benchmark image the F curves of the
SOD map, the paper's vote (output/<sod>/<ds>/gc_zoom), and each run. Bootstrap over images (2000 resamples, rng 0),
each resample also drawing one run (nested, as scripts/dec16_head_seed_boot.py):
  gain        mean over the runs of F^max(run) - F^max(SOD map), and its nested 95% interval
  vs vote     mean over the runs of F^max(run) - F^max(vote), its nested 95% interval, and its nested 90% interval for
              the two one-sided tests at +-.002 (level when that interval lies inside)
Checks (asserted, 1e-9): the SOD map and the vote reproduce results/dec18_headroom/headroom.json.

  python -I scripts/dec23_nested_runs.py --sod samba --runs samba_hz_oof_emb_s0 samba_hz_oof_emb_s1 samba_hz_oof_emb_s2 \
      --tag oof_emb --workers 30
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
DELTA = 0.002


def _image(id_, ds, sod, runs, has_vote):
    gt = data.load_gt(ds, id_)
    f = lambda run, sub: metrics.f_curve(data.read_png(data.run_dir(run, ds, sub) / f"{id_}.png"), gt)  # noqa: E731
    c_sod = f(sod, "sod")
    return np.stack([c_sod, f(sod, "gc_zoom") if has_vote else c_sod] + [f(r, "sod") for r in runs])


def pct(a, lo, hi):
    return [float(np.percentile(a, lo)), float(np.percentile(a, hi))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="one or more runs; nested draws one per resample")
    ap.add_argument("--datasets", nargs="+", default=data.EVAL_DATASETS,
                    help="Dec 23: also held-out sets; without stored vote maps there, only the gain over the SOD map")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    head = json.loads((ROOT / "results" / "dec18_headroom" / "headroom.json").read_text())[args.sod]
    res = {"sod": args.sod, "runs": args.runs, "b": args.b, "delta": DELTA, "datasets": {}}
    with Pool(args.workers) as pool:
        for ds in args.datasets:
            ids = data.list_ids(ds)
            has_vote = ds in data.EVAL_DATASETS
            C = np.stack(pool.map(partial(_image, ds=ds, sod=args.sod, runs=args.runs, has_vote=has_vote), ids,
                                  chunksize=8))                                          # n x (2 + runs) x 256
            F = C.mean(0).max(-1)
            if has_vote:
                assert abs(F[0] - head[ds]["sod"]) < 1e-9 and abs(F[1] - head[ds]["vote"]) < 1e-9, (ds, F[:2])
            n = len(ids)
            rng = np.random.default_rng(0)
            idx = rng.integers(0, n, size=(args.b, n))
            pick = rng.integers(0, len(args.runs), size=args.b)
            g_sod, g_vote = [], []
            for i in range(args.b):
                m = C[idx[i]].mean(0).max(-1)
                g_sod.append(m[2 + pick[i]] - m[0])
                g_vote.append(m[2 + pick[i]] - m[1])
            g_sod, g_vote = np.array(g_sod), np.array(g_vote)
            v90 = pct(g_vote, 5, 95)
            rec = {"n": n, "Fmax": {"sod": float(F[0]), "vote": float(F[1]), "runs": [float(x) for x in F[2:]]},
                   "gain_mean": float(F[2:].mean() - F[0]), "gain_nested95": pct(g_sod, 2.5, 97.5),
                   "vs_vote_mean": float(F[2:].mean() - F[1]), "vs_vote_nested95": pct(g_vote, 2.5, 97.5),
                   "vs_vote_nested90": v90, "level_with_vote": bool(-DELTA < v90[0] and v90[1] < DELTA),
                   "has_vote": has_vote}
            if not has_vote:                                         # the "vote" column is the SOD map there
                for k in ("vs_vote_mean", "vs_vote_nested95", "vs_vote_nested90", "level_with_vote"):
                    rec[k] = None
                rec["Fmax"]["vote"] = None
            res["datasets"][ds] = rec
            print(f"{args.tag} {ds} gain {rec['gain_mean']:+.4f} nested [{rec['gain_nested95'][0]:+.4f}, "
                  f"{rec['gain_nested95'][1]:+.4f}]" + (f" | vs vote {rec['vs_vote_mean']:+.4f} 95% "
                  f"[{rec['vs_vote_nested95'][0]:+.4f}, {rec['vs_vote_nested95'][1]:+.4f}] 90% "
                  f"[{v90[0]:+.4f}, {v90[1]:+.4f}] level {rec['level_with_vote']}" if has_vote else ""), flush=True)
    od = ROOT / "results" / "dec23_nested_runs"
    od.mkdir(parents=True, exist_ok=True)
    (od / f"{args.tag}.json").write_text(json.dumps(res, indent=1))
    print("check ok: sod and vote = headroom.json; wrote", od / f"{args.tag}.json")


if __name__ == "__main__":
    main()
