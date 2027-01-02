"""Dec 30 (CVIU review dec30a, r06/r09/r10): the cross-source test. Is the room that the adapted SAMs find on DUTS-TR the
DUTS group's labeling, or refinement that carries to other sources? Compares the paper's adapted SAMs trained on
DUTS-TR (out-of-fold Samba maps, 10553 images) with the same recipes trained on one half of THUR15K (released Samba
maps, 3117 or 3116 images; jobs/dec30/thurcv.sbatch, registered by scripts/dec30_thur_cv.py).

Groups (soft maps; each run's validation threshold is the curve index that maximizes the mean F over MSOD + MSRA-B1K
pooled, exactly as scripts/dec26_rungs.py, whose curve code is imported):
  duts_dec    SAM's mask decoder adapted on DUTS-TR            samba_oof_samft, _s1, _s2                   (paper "dec")
  duts_lora   the decoder + LoRA, adapted on DUTS-TR           samba_oof_samft_lora_s0..2                 (paper "lora")
  thur_dec    the decoder adapted on a THUR15K half            samba_thur{A,B}_dec_s0..2
  thur_lora   the decoder + LoRA adapted on a THUR15K half     samba_thur{A,B}_lora_s0..2
On THUR15K the THUR groups are cross-fitted: for seed s, each image is scored by the fold model that did not train on
it (the A-trained model on THUR15K-B and the B-trained model on THUR15K-A, each at its own validation threshold), which
gives three runs over all 6233 images. On every other set both fold models of a seed are scored, six runs.
Measure: F per image at the run's validation threshold ("ftune", primary). The Samba map at its validation threshold
is the reference (231 of 255, as the paper).

Interval: the two-level paired bootstrap of scripts/dec29_encoder.py, 2000 resamples, rng(0) per dataset: images with
replacement (shared by all groups), and within each group its runs with replacement, averaged.
Reported per set: each group's gain over the Samba map, and thur_m - duts_m for m in {dec, lora}.

Reading, fixed on Dec 30 2026 before any THUR15K run had finished:
  (i)   On THUR15K, thur_m - duts_m > 0 with a 95% interval above zero: training on the target's own source finds room
        that DUTS-TR training does not.
  (ii)  On DUTS-TE and DUT-OMRON (the DUTS group), thur_m - duts_m < 0 with a 95% interval below zero: part of the
        DUTS-TR gain there is tied to the DUTS source.
  Both (i) and (ii) for a method: its room is largely source-specific labeling. On ECSSD, PASCAL-S, HKU-IS, HRSOD-TE
  and UHRSD-TE (sources of neither), similar gains of the two groups indicate refinement that carries across sources.
  The THUR halves are a third of DUTS-TR's size, which favors DUTS-TR on every set; size cannot produce (i).

Checks (asserted unless --smoke): the Samba map's validation threshold is 231; every DUTS-TR run's threshold equals
rungs_dec27b.json; the duts groups' ftune means on the five benchmarks and THUR15K equal rungs_dec27b's dec and lora
means (1e-9); every THUR run's F^max on each set equals the value its training json stored (1e-3); the THUR halves are
disjoint and cover THUR15K (dec30_thur_cv.check).

  python scripts/dec30_thur_cv.py scripts/dec30_thurcv_eval.py --out results/dec30/thurcv.json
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
from dec26_rungs import _curves, has_maps, pval
import boot_weights

ROOT = Path(__file__).resolve().parents[1]
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
HR = ["HRSOD-TE-1k", "UHRSD-TE-1k"]
VAL = ["MSOD", "MSRA-B1K"]
S3 = range(3)
DUTS = {"duts_dec": [("samba_oof_samft", "samba_oof_samft_s1", "samba_oof_samft_s2")[s] for s in S3],
        "duts_lora": [f"samba_oof_samft_lora_s{s}" for s in S3]}
REF_KEY = {"duts_dec": "dec", "duts_lora": "lora"}
THUR = {f"thur_{m}": [(f"samba_thurA_{m}_s{s}", f"samba_thurB_{m}_s{s}") for s in S3] for m in ("dec", "lora")}
GROUPS = ["duts_dec", "duts_lora", "thur_dec", "thur_lora"]


def stored_fmax(tag, ds):
    for d in (ROOT / "results" / "samft", Path.home() / "sodsam" / "up" / "dec30"):
        f = d / f"{tag}.json"
        if f.exists():
            t = json.loads(f.read_text()).get("test", {})
            if ds in t:
                return t[ds]["Fmax"]
    return None


def curves(pool, tag, ds, ids):
    return np.stack(pool.map(partial(_curves, ds=ds, cols=[("run", tag)], scores=None), ids, chunksize=16))[:, 0]


def val_index(pool, tag, lim):
    cur = [curves(pool, tag, ds, lim(data.list_ids(ds))) for ds in VAL]
    return int(np.argmax(np.concatenate(cur).mean(0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--smoke", type=int, default=0, help="first N images per set; no checks")
    ap.add_argument("--ref", default=str(ROOT / "results" / "dec26_rungs" / "rungs_dec27b.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--thur-fold-suffix", default="",
                    help="'v': the Dec 30 evening follow-up runs samba_thur{A,B}v_* (jobs/dec30/thurcv_v.sbatch), whose "
                         "epoch was selected on 600 held-out images of the training half; decided after the first "
                         "analysis, so its reading is exploratory")
    ap.add_argument("--boot", choices=boot_weights.MODES, default="iid",
                    help="image resampling on THUR15K (scripts/boot_weights.py): iid as before, strata within its five "
                         "categories, or cluster over them; strata and cluster also add per-category gains")
    ap.add_argument("--duts-sub", action="store_true",
                    help="Dec 30 night (review dec30b r01 M2): the duts groups are the symmetric control runs "
                         "samba_dsub_{dec,lora}_s0..2 (jobs/dec30/duts_sub.sbatch: 2517 DUTS-TR images, epoch selected "
                         "on 600 held-out DUTS-TR images) instead of the paper's DUTS-TR decoders; the rungs_dec27b "
                         "checks of the duts groups are replaced by checks of each run's stored F^max")
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    global THUR, DUTS
    if args.duts_sub:
        DUTS = {f"duts_{m}": [f"samba_dsub_{m}_s{s}" for s in S3] for m in ("dec", "lora")}
    if args.thur_fold_suffix:
        x = args.thur_fold_suffix
        THUR = {f"thur_{m}": [(f"samba_thurA{x}_{m}_s{s}", f"samba_thurB{x}_{m}_s{s}") for s in S3]
                for m in ("dec", "lora")}
    lim = (lambda ids: ids[:args.smoke]) if args.smoke else (lambda ids: ids)
    import dec30_thur_cv
    if not args.smoke:
        dec30_thur_cv.check("samba")
    ref = json.loads(Path(args.ref).read_text())
    res = {"b": args.b, "smoke": args.smoke, "duts": DUTS, "thur": THUR, "datasets": {}, "checks": [],
           "reading": __doc__.split("Reading, fixed")[1].split("Checks")[0].strip()}
    if args.boot != "iid":
        res["boot"] = args.boot
    if args.duts_sub:
        res["duts_sub"] = True
    tags = [t for g in DUTS.values() for t in g] + [t for g in THUR.values() for pair in g for t in pair]
    for t in tags:
        for ds in VAL:
            assert has_maps(t, ds), ("missing maps", t, ds)
    with Pool(args.workers) as pool:
        thr = {t: val_index(pool, t, lim) for t in tags}
        thr_sod = val_index(pool, "samba", lim)
        res["thresholds"] = {"sod": 255 - thr_sod, **{t: 255 - i for t, i in thr.items()}}
        print("thresholds (0..255):", json.dumps(res["thresholds"]), flush=True)
        if not args.smoke:
            assert 255 - thr_sod == ref["thresholds"]["sod"] == 231, (thr_sod, ref["thresholds"]["sod"])
            if not args.duts_sub:
                for g, key in REF_KEY.items():
                    for s, t in enumerate(DUTS[g]):
                        assert 255 - thr[t] == ref["thresholds"][f"{key}_{s}"], (t, 255 - thr[t])
            res["checks"].append("Samba threshold as rungs_dec27b" if args.duts_sub
                                 else "Samba and DUTS-TR thresholds as rungs_dec27b")
        for ds in BENCH + HR + ["THUR15K"]:
            ids = lim(data.list_ids(ds))
            n = len(ids)
            pos = {i: k for k, i in enumerate(ids)}
            Cs = curves(pool, "samba", ds, ids)                                   # n x 256
            Vs = Cs[:, thr_sod]
            runs = {}                                                             # group -> list of (n,) F
            for g in DUTS:
                runs[g] = []
                for t in DUTS[g]:
                    assert has_maps(t, ds), ("missing maps", t, ds)
                    C = curves(pool, t, ds, ids)
                    if args.duts_sub and not args.smoke:
                        want = stored_fmax(t, ds)
                        assert want is not None and abs(C.mean(0).max() - want) < 1e-3, (t, ds, want)
                        res["checks"].append(f"{ds} {t} F^max as stored")
                    runs[g].append(C[:, thr[t]])
            for g in THUR:
                runs[g] = []
                for ta, tb in THUR[g]:
                    if ds == "THUR15K":                                           # cross-fitted: A-trained on B, B on A
                        V = np.full(n, np.nan)
                        for t, half in ((ta, "THUR15K-B"), (tb, "THUR15K-A")):
                            hid = lim(data.list_ids(half)) if not args.smoke else [i for i in data.list_ids(half)
                                                                                   if i in pos]
                            assert has_maps(t, half) or args.smoke, ("missing maps", t, half)
                            Ch = curves(pool, t, half, hid)
                            k = np.array([pos[i] for i in hid])
                            V[k] = Ch[:, thr[t]]
                            if not args.smoke:
                                want = stored_fmax(t, half)
                                assert want is not None and abs(Ch.mean(0).max() - want) < 1e-3, (t, half, want)
                                res["checks"].append(f"{half} {t} F^max as stored")
                        assert args.smoke or not np.isnan(V).any(), "cross-fit does not cover THUR15K"
                        keep = ~np.isnan(V)
                        runs[g].append(np.where(keep, V, 0.0))
                    else:
                        for t in (ta, tb):
                            assert has_maps(t, ds), ("missing maps", t, ds)
                            C = curves(pool, t, ds, ids)
                            if not args.smoke:
                                want = stored_fmax(t, ds)
                                assert want is not None and abs(C.mean(0).max() - want) < 1e-3, (t, ds, want)
                                res["checks"].append(f"{ds} {t} F^max as stored")
                            runs[g].append(C[:, thr[t]])
            V = {g: np.stack(runs[g], 1) for g in GROUPS}                         # n x k
            means = {g: float(V[g].mean()) for g in GROUPS}
            if not args.smoke and ds in ref["datasets"]:
                for g, key in (REF_KEY.items() if not args.duts_sub else ()):
                    want = ref["datasets"][ds]["ftune"]["means"][key]
                    assert abs(means[g] - want) < 1e-9, (ds, g, means[g], want)
                    res["checks"].append(f"{ds} {g} ftune mean as rungs_dec27b")
                assert abs(Vs.mean() - ref["datasets"][ds]["ftune"]["means"]["sod"]) < 1e-9, ds
            rng = np.random.default_rng(0)
            draw = boot_weights.sampler(ids, args.boot, ds)
            if args.boot != "iid" and ds == "THUR15K" and not args.smoke:
                assert len(boot_weights.categories(ids)[0]) == 5, boot_weights.categories(ids)[0]
            gain_d = {g: [] for g in GROUPS}
            diff_d = {m: [] for m in ("dec", "lora")}
            for _ in range(args.b):
                w = draw(rng)
                base = w @ Vs
                gm = {}
                for g in GROUPS:
                    k = V[g].shape[1]
                    r = rng.integers(0, k, size=k)
                    gm[g] = (w @ V[g])[r].mean() - base
                    gain_d[g].append(gm[g])
                for m in ("dec", "lora"):
                    diff_d[m].append(gm[f"thur_{m}"] - gm[f"duts_{m}"])
            rec = {"n": n, "sod": float(Vs.mean()), "means": means, "runs": {g: V[g].shape[1] for g in GROUPS},
                   "gain": {}, "thur-duts": {}}
            for g in GROUPS:
                d = np.array(gain_d[g])
                rec["gain"][g] = {"mean": means[g] - float(Vs.mean()), "ci": [float(x) for x in np.percentile(d, [2.5, 97.5])],
                                  "p": float(pval(d)), "run_sd": float((V[g].mean(0)).std(ddof=1))}
            for m in ("dec", "lora"):
                d = np.array(diff_d[m])
                rec["thur-duts"][m] = {"mean": means[f"thur_{m}"] - means[f"duts_{m}"],
                                       "ci": [float(x) for x in np.percentile(d, [2.5, 97.5])], "p": float(pval(d))}
            if args.boot != "iid" and ds == "THUR15K":                           # point gains within each category
                rec["by_category"] = {}
                for c, idx in zip(*boot_weights.categories(ids)):
                    gc = {g: float(V[g][idx].mean() - Vs[idx].mean()) for g in GROUPS}
                    rec["by_category"][c] = {"n": int(len(idx)), "gain": gc,
                                             **{f"thur-duts {m}": gc[f"thur_{m}"] - gc[f"duts_{m}"] for m in ("dec", "lora")}}
                    print(f"  {c} n {len(idx)}", " ".join(f"{g} {gc[g]:+.4f}" for g in GROUPS), flush=True)
            res["datasets"][ds] = rec
            print(ds, f"n {n} sod {Vs.mean():.4f}", " ".join(f"{g} {rec['gain'][g]['mean']:+.4f}" for g in GROUPS),
                  " ".join(f"thur-duts {m} {rec['thur-duts'][m]['mean']:+.4f} [{rec['thur-duts'][m]['ci'][0]:+.4f}, "
                           f"{rec['thur-duts'][m]['ci'][1]:+.4f}]" for m in ("dec", "lora")), flush=True)
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(res, indent=1))
    read = {}
    for m in ("dec", "lora"):
        t = res["datasets"]["THUR15K"]["thur-duts"][m]["ci"]
        i = t[0] > 0
        ii = all(res["datasets"][ds]["thur-duts"][m]["ci"][1] < 0 for ds in ("DUTS-TE", "DUT-OMRON"))
        read[m] = {"i_thur_better_on_thur": bool(i), "ii_duts_better_on_duts_group": bool(ii),
                   "source_specific": bool(i and ii)}
    res["reading_result"] = read
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("READING", json.dumps(read), flush=True)
    print(f"THURCV_EVAL_DONE checks {len(res['checks'])}", flush=True)


if __name__ == "__main__":
    main()
