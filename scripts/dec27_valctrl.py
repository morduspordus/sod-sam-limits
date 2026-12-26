"""Dec 27 (reviews dec26b item 4): the controls of Sects. 4.3 and 4.4 at validation thresholds.

Each soft map's threshold is the f_curve index that maximizes its mean F over the pooled validation images MSOD +
MSRA-B1K (as scripts/dec24_heldout_holm.tune_thresholds and dec26_measures). The votes, the null votes and SAM's
masks are binary, so their F does not depend on a threshold: only the SOD map's F changes, from its F^max to its F at
its validation threshold, and a difference between two binary outputs is the same under both measures.

  --part models   the seven SOD models (results/dec18_headroom/curves, the stored per-image F curves of the SOD map and
                  the vote): each model's validation threshold, the vote's gain at it with a paired 95% bootstrap
                  interval (2000 resamples, rng 0), the per-image oracle at it (per image the best of the SOD map
                  binarized at its threshold and SAM's three masks, output/<m>/<ds>/sam_mask_zoom) and the vote's share
                  of the oracle's gain; Samba's two SAM-free null votes (gc_null_ens2: SelfReformer, VSCode-S, VST++-B;
                  gc_null_ens: MDSAM in place of SelfReformer) with their gain and their share of the vote's gain; the
                  exact permutation test over the 35 labelings of three of the seven models as earlier
                  (scripts/dec22_model_perm.perm_test) on the gain and the share; the three fusion-head runs nested
                  over runs (each resample draws one run), Samba and SelfReformer, each run at its own threshold.
  --part retune   the vote with its tuning variance: the paper's vote and the retuned votes of results/dec15_retune
                  (same params lists), regenerated as scripts/dec15_retune_eval.py does, nested bootstrap (each
                  resample draws one retuned vote) of the gain over the SOD map at its validation threshold.

Checks (asserted): every F^max reproduces its stored value (headroom.json, dec15_retune/<ds>.json, dec26_measures
for the heads, 1e-9 / 1e-6); Samba's and SelfReformer's thresholds equal those of dec26_measures; each binary output's
curve is constant over the indices 0..254, so its F at any threshold is one number.

  python -I scripts/dec27_valctrl.py --part models --workers 12
  python -I scripts/dec27_valctrl.py --part retune --workers 12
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

from sodsam import data, metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "dec27_valctrl"
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
VAL = ["MSOD", "MSRA-B1K"]
MODELS = ("selfreformer", "samba", "mdsam", "vscode", "vstpp", "u2net", "u2netp")
B = 2000


def pct(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def _val_curve(id_, run, ds):
    return metrics.f_curve(data.read_png(data.run_dir(run, ds, "sod") / f"{id_}.png"), data.load_gt(ds, id_))


def threshold(pool, run):
    curves = []
    for ds in VAL:
        ids = data.list_ids(ds)
        d = data.run_dir(run, ds, "sod")
        assert all((d / f"{i}.png").exists() for i in ids), ("missing validation maps", run, ds)
        curves += pool.map(partial(_val_curve, run=run, ds=ds), ids, chunksize=16)
    assert len(curves) == 1217, len(curves)
    return int(np.argmax(np.mean(curves, axis=0)))


def binary_f(c):
    """F of a binary output from its curve: constant over the indices 0..254."""
    c = np.asarray(c)
    assert np.allclose(c[..., :255], c[..., :1], atol=1e-12), "not a binary output"
    return c[..., 0]


def _masks_f(id_, m, ds):
    gt = data.load_gt(ds, id_)
    d = data.run_dir(m, ds, "sam_mask_zoom")
    return [float(binary_f(metrics.f_curve((data.read_png(d / f"{id_}_{k}.png") > 0).astype(np.uint8) * 255, gt)))
            for k in (1, 2, 3)]


def _null_f(id_, ds, sub):
    gt = data.load_gt(ds, id_)
    a = data.read_png(data.run_dir("samba", ds, sub) / f"{id_}.png")
    assert set(np.unique(a)) <= {0, 255}, (ds, sub, id_)
    return float(binary_f(metrics.f_curve(a, gt)))


def _run_curve(id_, run, ds):
    return metrics.f_curve(data.read_png(data.run_dir(run, ds, "sod") / f"{id_}.png"), data.load_gt(ds, id_))


def part_models(pool):
    head = json.loads((ROOT / "results" / "dec18_headroom" / "headroom.json").read_text())
    meas = json.loads((ROOT / "results" / "dec26_measures" / "measures.json").read_text())["models"]
    out = {"thresholds": {}, "models": {}, "nulls": {}, "heads": {}, "perm": {}}
    for m in MODELS:
        out["thresholds"][m] = threshold(pool, m)
        print(m, "validation threshold index", out["thresholds"][m], flush=True)
    for m in ("samba", "selfreformer"):
        assert out["thresholds"][m] == meas[m]["thresholds"]["sod_0"][0], (m, out["thresholds"][m])
    rng_all = {}
    for m in MODELS:
        t = out["thresholds"][m]
        out["models"][m] = {}
        for ds in BENCH:
            z = np.load(ROOT / "results" / "dec18_headroom" / "curves" / f"curves_{m}_{ds}.npz")
            S, V = z["sod"].astype(np.float64), z["vote"].astype(np.float64)
            ids = data.list_ids(ds)
            assert len(ids) == len(S) == head[m][ds]["n"], (m, ds)
            # the stored curves are float32: 2e-6
            assert abs(S.mean(0).max() - head[m][ds]["sod"]) < 2e-6 and abs(V.mean(0).max() - head[m][ds]["vote"]) < 2e-6
            M = np.array(pool.map(partial(_masks_f, m=m, ds=ds), ids, chunksize=16))           # n x 3
            # the stored oracle reproduces from the masks: per image the best of the SOD curve and the masks
            O = np.array(z["oracle_all"], dtype=np.float64)
            best = np.where(M.max(1) > S.max(1), M.max(1), np.nan)
            ok = ~np.isnan(best)
            assert np.allclose(O[ok, 0], best[ok], atol=1e-6), (m, ds, "oracle")
            s, v = S[:, t], binary_f(V)
            o = np.maximum(s, M.max(1))
            n = len(s)
            rng = np.random.default_rng(0)
            gb, shb, smax = [], [], []
            for _ in range(B):
                ix = rng.integers(0, n, n)
                g = v[ix].mean() - s[ix].mean()
                gb.append(g)
                shb.append(g / (o[ix].mean() - s[ix].mean()))
            gain, og = float(v.mean() - s.mean()), float(o.mean() - s.mean())
            out["models"][m][ds] = {"n": n, "sod_ftune": float(s.mean()), "sod_fmax": float(S.mean(0).max()),
                                    "vote": float(v.mean()), "gain": gain, "gain_ci": pct(gb),
                                    "gain_fmax": float(v.mean() - S.mean(0).max()),
                                    "oracle_gain": og, "share": gain / og, "share_ci": pct(shb),
                                    "share_fmax": head[m][ds]["vote_share_of_oracle_gain"]}
            rng_all[(m, ds)] = (s, v, o)
            r = out["models"][m][ds]
            print(f"{m:12s} {ds:9s} t={t} sod {r['sod_ftune']:.4f} (Fmax {r['sod_fmax']:.4f}) gain {gain:+.4f} "
                  f"[{r['gain_ci'][0]:+.4f}, {r['gain_ci'][1]:+.4f}] (Fmax {r['gain_fmax']:+.4f}) share {r['share']:.1%} "
                  f"[{r['share_ci'][0]:.1%}, {r['share_ci'][1]:.1%}] (Fmax {r['share_fmax']:.1%})", flush=True)
    # Samba's SAM-free null votes
    for sub in ("gc_null_ens2", "gc_null_ens"):
        out["nulls"][sub] = {}
        for ds in BENCH:
            s, v, _ = rng_all[("samba", ds)]
            ids = data.list_ids(ds)
            u = np.array(pool.map(partial(_null_f, ds=ds, sub=sub), ids, chunksize=16))
            n = len(u)
            rng = np.random.default_rng(0)
            gb, shb, db = [], [], []
            for _ in range(B):
                ix = rng.integers(0, n, n)
                gn, gv = u[ix].mean() - s[ix].mean(), v[ix].mean() - s[ix].mean()
                gb.append(gn)
                shb.append(gn / gv)
                db.append(gv - gn)
            gn, gv = float(u.mean() - s.mean()), float(v.mean() - s.mean())
            out["nulls"][sub][ds] = {"null_f": float(u.mean()), "gain": gn, "gain_ci": pct(gb), "share": gn / gv,
                                     "share_ci": pct(shb), "vote_minus_null": gv - gn, "vote_minus_null_ci": pct(db)}
            print(f"null {sub:13s} {ds:9s} gain {gn:+.4f} [{pct(gb)[0]:+.4f}, {pct(gb)[1]:+.4f}] share {gn / gv:.0%} "
                  f"[{pct(shb)[0]:.0%}, {pct(shb)[1]:.0%}] vote-null {gv - gn:+.4f}", flush=True)
    # the permutation test over models, on the gain and the share at validation thresholds
    import dec22_model_perm as P
    assert set(P.MODELS) == set(MODELS), P.MODELS
    for q in ("gain", "share"):
        xs = {m: np.array([out["models"][m][ds][q] for ds in BENCH]) for m in MODELS}
        obs, p = P.perm_test(xs)
        mobs, mp = P.perm_test({m: float(np.mean(x)) for m, x in xs.items()})
        sep = [bool(min(xs[m][j] for m in P.EARLIER) > max(xs[m][j] for m in MODELS if m not in P.EARLIER))
               for j in range(len(BENCH))]
        out["perm"][q] = {"per_benchmark": {d: {"D": float(obs[j]), "p": float(p[j]), "all_earlier_above": sep[j]}
                                            for j, d in enumerate(BENCH)},
                          "mean": {"D": float(mobs), "p": float(mp)}}
        print("perm", q, " ".join(f"{d} p={p[j]:.3f}{'*' if sep[j] else ''}" for j, d in enumerate(BENCH)),
              f"mean p={mp:.3f}", flush=True)
    # the fusion head, three runs nested, each run at its own validation threshold (dec26_measures)
    for sod, runs in (("samba", ["samba_hz", "samba_hz_s1", "samba_hz_s2"]),
                      ("selfreformer", ["selfreformer_hz", "selfreformer_hz_s1", "selfreformer_hz_s2"])):
        th = [meas[sod]["thresholds"][f"head_{j}"][0] for j in range(3)]
        out["heads"][sod] = {"thresholds": th}
        for ds in BENCH:
            s = rng_all[(sod, ds)][0]
            ids = data.list_ids(ds)
            R = []
            for j, r in enumerate(runs):
                C = np.array(pool.map(partial(_run_curve, run=r, ds=ds), ids, chunksize=16), dtype=np.float64)
                ref = meas[sod]["datasets"][ds]["rows"]["head"]["Fmax_runs"][j]
                assert abs(C.mean(0).max() - ref) < 1e-6, (sod, r, ds, C.mean(0).max(), ref)
                R.append(C[:, th[j]])
            R = np.stack(R)                                                                     # runs x n
            n = R.shape[1]
            rng = np.random.default_rng(0)
            nb = []
            for _ in range(B):
                ix = rng.integers(0, n, n)
                k = int(rng.integers(0, 3))
                nb.append(R[k, ix].mean() - s[ix].mean())
            g = float(R.mean(1).mean() - s.mean())
            ci = pct(nb)
            out["heads"][sod][ds] = {"gain": g, "nested_ci": ci, "runs": (R.mean(1) - s.mean()).tolist()}
            print(f"head {sod:12s} {ds:9s} gain {g:+.4f} nested [{ci[0]:+.4f}, {ci[1]:+.4f}]", flush=True)
    return out


def part_retune(pool):
    import dec15_retune_eval as E
    from sodsam import pipeline
    meas = json.loads((ROOT / "results" / "dec26_measures" / "measures.json").read_text())["models"]
    t = meas["samba"]["thresholds"]["sod_0"][0]
    out = {"threshold": t, "datasets": {}}
    for ds in BENCH:
        ref = json.loads((ROOT / "results" / "dec15_retune" / f"{ds}.json").read_text())
        # the retuned votes' jsons were moved from results/tune2 to results/dec15_retune
        paths = [ROOT / p if (ROOT / p).exists() else ROOT / "results" / "dec15_retune" / Path(p).name
                 for p in ref["params"]]
        res = [json.loads(q.read_text()) for q in paths]
        models = {tuple(r["model"]) for r in res}
        assert len(models) == 1
        model = models.pop()
        params = [r["params"] for r in res]
        ids = data.list_ids(ds)
        scores = pipeline.load_scores("samba", ds, "mask_zoom")
        C = np.stack(pool.map(partial(E._image, ds=ds, params=params, model=model, scores=scores), ids, chunksize=8))
        S, V = C[:, 0], C[:, 1:]
        assert abs(E.fmax(S) - ref["fmax_sod"]) < 1e-9 and abs(E.fmax(V[:, 0]) - ref["fmax_paper_vote"]) < 1e-9, ds
        K = V.shape[1] - 1
        g_ref = np.array([E.fmax(V[:, 1 + k]) - E.fmax(S) for k in range(K)])
        assert np.allclose(g_ref, ref["retuned_gains"], atol=1e-9), ds
        s, v = S[:, t], binary_f(V)                                                              # n, n x (1 + K)
        n = len(s)
        rng = np.random.default_rng(0)
        pb, nb = [], []
        for _ in range(B):
            ix = rng.integers(0, n, n)
            k = 1 + int(rng.integers(0, K))
            pb.append(v[ix, 0].mean() - s[ix].mean())
            nb.append(v[ix, k].mean() - s[ix].mean())
        gains = v[:, 1:].mean(0) - s.mean()
        out["datasets"][ds] = {"gain_paper": float(v[:, 0].mean() - s.mean()), "boot_paper": pct(pb),
                               "boot_nested": pct(nb), "nested_p_gt0": float(np.mean(np.array(nb) > 0)),
                               "retuned_min": float(gains.min()), "retuned_max": float(gains.max()),
                               "retuned_mean": float(gains.mean())}
        r = out["datasets"][ds]
        print(f"retune {ds:9s} paper {r['gain_paper']:+.4f} [{pct(pb)[0]:+.4f}, {pct(pb)[1]:+.4f}] nested "
              f"[{pct(nb)[0]:+.4f}, {pct(nb)[1]:+.4f}] P(>0) {r['nested_p_gt0']:.3f} retuned {gains.min():+.4f}.."
              f"{gains.max():+.4f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["models", "retune"], required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool:
        out = part_models(pool) if args.part == "models" else part_retune(pool)
    (OUT / f"{args.part}.json").write_text(json.dumps(out, indent=1))
    print("wrote", OUT / f"{args.part}.json")


if __name__ == "__main__":
    main()
