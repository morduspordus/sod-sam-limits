"""Dec 25 (reviews dec25b r2, r3): two checks of the second protocol on the five benchmarks, nested over runs.

A. Validation thresholds (r2 M2). Every soft map is scored by the mean per-image F at the threshold that maximizes its mean F
   on MSOD + MSRA-B1K (the thresholds of results/dec24_heldout_holm/heldout_holm_ftune.json, computed by
   scripts/dec24_heldout_holm.py --measure ftune: Samba's map 231, each run its own). Reported: each rung minus the Samba map
   and minus the vote (the vote is binary, so its score is its F^max), with nested 95% intervals.
B. Adapted SAM against the frozen-SAM heads trained on the same DUTS-TR data (r3 M2): decoder - head, LoRA - head,
   LoRA - head with SAM's embedding, decoder - head with SAM's embedding, under F^max and at validation thresholds.

Rungs (three runs each): oof (DUTS-TR head), oofemb (with SAM's embedding), colreg (colour regions), dec (decoder), lora
(decoder + LoRA); head = our head's first run (the only run with a validation threshold). Each bootstrap resample (2000,
rng 0) draws one run per rung. Checks: Samba's and the vote's F^max equal results/dec18_headroom/headroom.json (1e-9);
every run's F^max equals its stored value (results/heads, dec23_nested_runs, results/head/<tag>.json, or
results/samft/<tag>.json of code_dec9; 1e-6, 1e-3 for the adapted SAMs re-evaluated on another GPU).

  python -I scripts/dec25_bench_checks.py --thresholds <heldout_holm_ftune.json> --samft-ref <code_dec9/results/samft> --workers 30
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

from dec24_head_2x2 import stored  # noqa: E402
from dec24_head_controls import stored_new  # noqa: E402
from sodsam import data, metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SETS = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
RUNS = {"head": ["samba_hz"],
        "oof": [f"samba_hz_oof_s{s}" for s in range(3)],
        "oofemb": [f"samba_hz_oof_emb_s{s}" for s in range(3)],
        "colreg": [f"samba_hz_oof_colreg_s{s}" for s in range(3)],
        "dec": ["samba_oof_samft", "samba_oof_samft_s1", "samba_oof_samft_s2"],
        "lora": [f"samba_oof_samft_lora_s{s}" for s in range(3)]}
B_PAIRS = [("dec", "oof"), ("lora", "oof"), ("dec", "oofemb"), ("lora", "oofemb")]


def _image(id_, ds, tags):
    gt = data.load_gt(ds, id_)
    out = [metrics.f_curve(data.read_png(data.run_dir("samba", ds, "sod") / f"{id_}.png"), gt),
           metrics.f_curve(data.read_png(data.run_dir("samba", ds, "gc_zoom") / f"{id_}.png"), gt)]
    out += [metrics.f_curve(data.read_png(data.run_dir(t, ds, "sod") / f"{id_}.png"), gt) for t in tags]
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresholds", required=True)
    ap.add_argument("--samft-ref", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--b", type=int, default=2000)
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    thr255 = json.loads(Path(args.thresholds).read_text())["thresholds"]          # key -> threshold 0..255
    # column order: sod, vote, then the runs; their f_curve index at the validation threshold (index = 255 - threshold)
    keys = ["sod", "vote"] + [f"{g}_{j}" for g, rs in RUNS.items() for j in range(len(rs))]
    tags = [r for rs in RUNS.values() for r in rs]
    tidx = np.array([255 - thr255["sod"], 255 - 128] + [255 - thr255[k] for k in keys[2:]])
    off = {}
    o = 2
    for g, rs in RUNS.items():
        off[g] = (o, len(rs))
        o += len(rs)
    head = json.loads((ROOT / "results" / "dec18_headroom" / "headroom.json").read_text())["samba"]
    res = {"thresholds": thr255, "b": args.b, "datasets": {}}
    nchk = 0
    with Pool(args.workers) as pool:
        for ds in SETS:
            ids = data.list_ids(ds)
            C = np.stack(pool.map(partial(_image, ds=ds, tags=tags), ids, chunksize=8))      # n x K x 256
            n = len(ids)
            Fm = C.mean(0).max(-1)                                                          # F^max per column
            assert abs(Fm[0] - head[ds]["sod"]) < 1e-9 and abs(Fm[1] - head[ds]["vote"]) < 1e-9, (ds, Fm[:2])
            for k, t in zip(keys[2:], tags):
                s = stored(t, ds)
                if s is None:
                    s = stored_new(t, ds)
                tol = 1e-6
                if s is None:
                    s = json.loads((Path(args.samft_ref) / f"{t}.json").read_text())["test"][ds]["Fmax"]
                    tol = 1e-3
                assert abs(Fm[keys.index(k)] - s) < tol, (ds, t, Fm[keys.index(k)], s)
                nchk += 1
            V = C[np.arange(n)[:, None], np.arange(C.shape[1])[None], tidx[None]]           # n x K, F at the threshold

            def stats(m):                      # m: K scores -> rung means and the contrasts
                g = {gname: float(np.mean(m[a:a + k])) for gname, (a, k) in off.items()}
                d = {f"{r}-sod": g[r] - m[0] for r in RUNS}
                d.update({f"{r}-vote": g[r] - m[1] for r in RUNS})
                d.update({f"{a}-{b}": g[a] - g[b] for a, b in B_PAIRS})
                d["vote-sod"] = m[1] - m[0]
                return d

            pt = {"fmax": stats(Fm), "ftune": stats(V.mean(0))}
            rng = np.random.default_rng(0)
            bs = {meas: {k: [] for k in pt[meas]} for meas in pt}
            for _ in range(args.b):
                w = np.bincount(rng.integers(0, n, size=n), minlength=n) / n
                pick = np.zeros(C.shape[1], bool)
                pick[:2] = True
                for gname, (a, k) in off.items():
                    pick[a + rng.integers(0, k)] = True
                mf = np.tensordot(w, C, axes=(0, 0)).max(-1)
                mv = w @ V
                for meas, m in (("fmax", mf), ("ftune", mv)):
                    # nested: each rung's mean over its drawn run only
                    mm = np.where(pick, m, np.nan)
                    g = {gname: float(np.nanmean(mm[a:a + k])) for gname, (a, k) in off.items()}
                    d = {f"{r}-sod": g[r] - m[0] for r in RUNS}
                    d.update({f"{r}-vote": g[r] - m[1] for r in RUNS})
                    d.update({f"{a}-{b}": g[a] - g[b] for a, b in B_PAIRS})
                    d["vote-sod"] = m[1] - m[0]
                    for k, v in d.items():
                        bs[meas][k].append(v)
            rec = {"n": n, "Fmax": [float(x) for x in Fm], "Ftune": [float(x) for x in V.mean(0)], "keys": keys}
            for meas in pt:
                rec[meas] = {k: {"mean": v, "ci": [float(x) for x in np.percentile(bs[meas][k], [2.5, 97.5])]}
                             for k, v in pt[meas].items()}
            res["datasets"][ds] = rec
            for meas in pt:
                print(ds, meas, " | ".join(f"{k} {rec[meas][k]['mean']:+.4f} [{rec[meas][k]['ci'][0]:+.4f}, "
                                           f"{rec[meas][k]['ci'][1]:+.4f}]" for k in pt[meas]), flush=True)
    od = ROOT / "results" / "dec25_bench_checks"
    od.mkdir(parents=True, exist_ok=True)
    (od / "bench_checks.json").write_text(json.dumps(res, indent=1))
    print(f"check ok: Samba and vote = headroom.json, {nchk} run F^max values = stored; wrote {od / 'bench_checks.json'}")


if __name__ == "__main__":
    main()
