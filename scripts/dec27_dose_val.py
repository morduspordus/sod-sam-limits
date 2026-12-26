"""Dec 27 (reviews dec26b item 4): the dose-response of Sect. 4.4 at validation thresholds.

For one degraded set of Samba's maps (samba_obj, samba_col: dose 1, scripts/dec23_degrade_samba.py; samba_{obj,col,mor}_fNNN:
scripts/dec24_dose_degrade.py), as scripts/dec23_obj_eval.py: per benchmark image the F curve of the degraded SOD map,
of the vote tuned on this set's masks (fuse2, the tune2 json's model and parameters) and F of SAM's three masks.
The SOD map's threshold is the f_curve index that maximizes its mean F over MSOD + MSRA-B1K (its degraded maps there).
The vote and the masks are binary. Per benchmark: the vote's gain over the SOD map at that threshold with a paired 95%
bootstrap interval (2000 resamples, rng 0), the per-image oracle at it (best of the binarized SOD map and the masks),
and the vote's share of the oracle's gain.

Checks (asserted, 1e-9): F^max of the SOD map, the vote and the F^max oracle (per image the curve of the largest max,
ties to the SOD map, as dec18_headroom) reproduce the stored eval json (results/dec24_dose/eval_<tag>.json or
results/dec23_degrade_samba/eval_<tag>.json); every binary curve is constant over the indices 0..254.

  python -I scripts/dec27_dose_val.py --sod-model samba_obj_f050 --tune-json <tune2 json> --workers 8
"""
import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from sodsam import data, metrics, pipeline
from sodsam.fusion2 import fuse2, prepare

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "dec27_dose_val"
P = "mask_zoom"
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
VAL = ["MSOD", "MSRA-B1K"]
B = 2000


def pct(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def bf(c):
    c = np.asarray(c)
    assert np.allclose(c[:255], c[0], atol=1e-12), "not binary"
    return float(c[0])


def _val_curve(id_, m, ds):
    return metrics.f_curve(data.read_png(data.run_dir(m, ds, "sod") / f"{id_}.png"), data.load_gt(ds, id_))


def _image(id_, m, ds, model, params, scores):
    gt = data.load_gt(ds, id_)
    sod = data.read_png(data.run_dir(m, ds, "sod") / f"{id_}.png")
    c_sod = metrics.f_curve(sod, gt)
    d = data.run_dir(m, ds, f"sam_{P}")
    masks = [(data.read_png(d / f"{id_}_{k}.png") > 0).astype(np.uint8) * 255 for k in (1, 2, 3)]
    c_sam = [metrics.f_curve(x, gt) for x in masks]
    inp = pipeline.load_inputs(m, ds, P, id_, scores)
    assert np.array_equal(inp["sod"], sod)
    for k in range(3):
        assert np.array_equal(inp["sam"][k].astype(bool), masks[k] > 0), (ds, id_, k)
    vote = fuse2(prepare(inp), *model, params)
    assert set(np.unique(vote)) <= {0, 255}, (ds, id_)
    c_vote = metrics.f_curve(vote, gt)
    cs = [c_sod] + c_sam
    best = cs[int(np.argmax([c.max() for c in cs]))]
    return c_sod.astype(np.float64), bf(c_vote), [bf(c) for c in c_sam], best.astype(np.float64), c_vote.astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", required=True)
    ap.add_argument("--tune-json", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    m = args.sod_model
    tj = json.loads(Path(args.tune_json).read_text())
    assert tj["prompt"] == P and tj["args"]["sod_model"] == m, args.tune_json
    model, params = tuple(tj["model"]), tj["params"]
    refp = ROOT / "results" / ("dec23_degrade_samba" if m in ("samba_obj", "samba_col") else "dec24_dose") / f"eval_{m}.json"
    ref = json.loads(refp.read_text())
    assert ref["params"] == params, "not the stored vote"
    out = {"sod_model": m, "tune_json": Path(args.tune_json).name, "datasets": {}}
    with Pool(args.workers) as pool:
        curves = []
        for ds in VAL:
            ids = data.list_ids(ds)
            curves += pool.map(partial(_val_curve, m=m, ds=ds), ids, chunksize=16)
        assert len(curves) == 1217
        t = int(np.argmax(np.mean(curves, axis=0)))
        out["threshold"] = t
        print(m, "validation threshold index", t, flush=True)
        for ds in BENCH:
            ids = data.list_ids(ds)[:args.limit]
            scores = pipeline.load_scores(m, ds, P)
            R = pool.map(partial(_image, m=m, ds=ds, model=model, params=params, scores=scores), ids, chunksize=8)
            S = np.stack([r[0] for r in R])
            v = np.array([r[1] for r in R])
            M = np.array([r[2] for r in R])
            O = np.stack([r[3] for r in R])
            Vc = np.stack([r[4] for r in R])
            if args.limit is None:
                rr = ref["datasets"][ds]["Fmax"]
                for k, x in (("sod", S), ("vote", Vc), ("oracle", O)):
                    assert abs(x.mean(0).max() - rr[k]) < 1e-9, (ds, k, x.mean(0).max(), rr[k])
            s = S[:, t]
            o = np.maximum(s, M.max(1))
            n = len(s)
            rng = np.random.default_rng(0)
            gb, shb = [], []
            for _ in range(B):
                ix = rng.integers(0, n, n)
                g = v[ix].mean() - s[ix].mean()
                gb.append(g)
                shb.append(g / (o[ix].mean() - s[ix].mean()))
            g, og = float(v.mean() - s.mean()), float(o.mean() - s.mean())
            out["datasets"][ds] = {"n": n, "sod_ftune": float(s.mean()), "sod_fmax": float(S.mean(0).max()),
                                   "vote": float(v.mean()), "gain": g, "gain_ci": pct(gb), "oracle_gain": og,
                                   "share": g / og, "share_ci": pct(shb),
                                   "gain_fmax": float(v.mean() - S.mean(0).max())}
            print(f"{m} {ds} sod {s.mean():.4f} (Fmax {S.mean(0).max():.4f}) gain {g:+.4f} [{pct(gb)[0]:+.4f}, "
                  f"{pct(gb)[1]:+.4f}] (Fmax gain {v.mean() - S.mean(0).max():+.4f}) share {g / og:.1%}", flush=True)
    if args.limit is None:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{m}.json").write_text(json.dumps(out, indent=1))
        print("wrote", OUT / f"{m}.json")
        print("DOSEVAL_OK")


if __name__ == "__main__":
    main()
