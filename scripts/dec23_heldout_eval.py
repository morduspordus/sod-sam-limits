"""Dec 23 (review i, major 2): the paper's probes and rungs on HRSOD-TE-1k and UHRSD-TE-1k, benchmarks that no design
choice saw, after the check that the held-out pipeline (jobs/dec23_heldout/gpu.sbatch) reproduces the stored DUTS-TE
outputs on DUTS-TE-Chk40 (the first 40 DUTS-TE ids).

Per image, the F curves (metrics.f_curve) of
  sod                    the SOD map
  conf, conf_p2          SAM's most confident mask with the paper's prompt (mask_zoom) and the box prompt
  vote, vote_p2          the vote with the paper's tuned parameters (tune2 json of each prompt, fusion2.fuse2)
  oracle, oracle_p2      per image the best of the SOD map and SAM's three masks (ties to the SOD map)
  head                   the paper's first-run head (<m>_hz_ho)
  oof_s*, oofemb_s*      Samba only: the DUTS-TR out-of-fold heads without / with SAM's embedding, three runs
  dec_s*, lora_s*        Samba only: the DUTS-TR adapted decoder without / with LoRA, three runs
Per held-out set: F^max of each; the gain of each over the SOD map with its paired 95% bootstrap interval (2000
resamples, rng(0)); for the three-run groups the mean gain over the runs and a nested interval (each resample also
draws one run); the vote's and the head's share of the oracle's gain.

Check on DUTS-TE-Chk40 (against the stored DUTS-TE outputs of the same ids; tolerances because SAM and the heads ran
on another GPU): SOD maps (mean |diff| <= 1/255), SAM masks (mean IoU >= .98), the vote (pixel agreement >= .99),
the heads and adapted SAMs (mean |diff| of the soft maps <= 4/255). Printed and asserted; the per-check numbers go
to the output json.

  python -I scripts/dec23_heldout_run.py scripts/dec23_heldout_eval.py --workers 30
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
CHK, HELDOUT = "DUTS-TE-Chk40", ["HRSOD-TE-1k", "UHRSD-TE-1k"]
PROMPTS = {"": "mask_zoom", "_p2": "mask_zoom_logit_box"}
TUNE = "results/tune2/{m}_MSOD+MSRA-B1K+MSRA-B4K_{p}_linear_paper_binary_all.json"
RUNS = {"samba": {"head": ["samba_hz_ho"], "oof": [f"samba_hz_oof_s{s}_ho" for s in range(3)],
                  "oofemb": [f"samba_hz_oof_emb_s{s}_ho" for s in range(3)],
                  "dec": ["samba_oof_samft", "samba_oof_samft_s1", "samba_oof_samft_s2"],
                  "lora": [f"samba_oof_samft_lora_s{s}" for s in range(3)]},
        "selfreformer": {"head": ["selfreformer_hz_ho"]}}
# the stored DUTS-TE outputs that the check set must reproduce (tag of the held-out run -> stored tag)
STORED = {"samba_hz_ho": "samba_hz", "selfreformer_hz_ho": "selfreformer_hz",
          **{f"samba_hz_oof_s{s}_ho": f"samba_hz_oof_s{s}" for s in range(3)},
          **{f"samba_hz_oof_emb_s{s}_ho": f"samba_hz_oof_emb_s{s}" for s in range(3)}}


def load_vote_model(m, p):
    tj = json.loads((ROOT / TUNE.format(m=m, p=p)).read_text())
    a = tj["args"]
    assert tj["prompt"] == p and a["sod_model"] == m and tj["tune"]["n"] == 5167, (m, p)
    assert (a["n_random"], a["rounds"], a["n_refine"], a["seed"]) == (300, 2, 80, 0), a
    assert (a["unary"], a["pairwise"], a["output"]) == ("linear", "paper", "binary"), a
    return tuple(tj["model"]), tj["params"]


def _best(cs):
    return cs[int(np.argmax([c.max() for c in cs]))]


def _image(id_, m, ds, votes, scores, runs):
    gt = data.load_gt(ds, id_)
    sod = data.read_png(data.run_dir(m, ds, "sod") / f"{id_}.png")
    c_sod = metrics.f_curve(sod, gt)
    out = {"sod": c_sod}
    for suf, p in PROMPTS.items():
        inp = pipeline.load_inputs(m, ds, p, id_, scores[suf])
        assert np.array_equal(inp["sod"], sod)
        masks = [k.astype(bool) for k in inp["sam"]]
        cs = [metrics.f_curve(k.astype(np.uint8) * 255, gt) for k in masks]
        v = fuse2(prepare(inp), *votes[suf][0], votes[suf][1])
        out["vote" + suf] = metrics.f_curve(v, gt)
        out["conf" + suf] = cs[int(np.argmax(inp["scores"]))]
        out["oracle" + suf] = _best([c_sod] + cs)
        if ds == CHK and suf == "":
            ref = data.read_png(data.run_dir(m, "DUTS-TE", "gc_zoom") / f"{id_}.png") > 0
            out["chk_vote_agree"] = float(((v > 0) == ref).mean())
            ref_sam = [data.read_png(data.run_dir(m, "DUTS-TE", "sam_mask_zoom") / f"{id_}_{k}.png") > 0 for k in (1, 2, 3)]
            out["chk_sam_iou"] = float(np.mean([(a & b).sum() / max((a | b).sum(), 1) for a, b in zip(masks, ref_sam)]))
            ref_sod = data.read_png(data.run_dir(m, "DUTS-TE", "sod") / f"{id_}.png")
            out["chk_sod_mad"] = float(np.abs(sod.astype(float) - ref_sod).mean())
    for group, tags in runs.items():
        for k, t in enumerate(tags):
            x = data.read_png(data.run_dir(t, ds, "sod") / f"{id_}.png")
            out[f"{group}_{k}"] = metrics.f_curve(x, gt)
            if ds == CHK:
                rp = data.run_dir(STORED.get(t, t), "DUTS-TE", "sod") / f"{id_}.png"
                if rp.exists():                           # stored maps of some rungs exist only locally (checked there)
                    out[f"chk_{group}_{k}_mad"] = float(np.abs(x.astype(float) - data.read_png(rp)).mean())
    return out


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def _curve(id_, run, ds):
    return metrics.f_curve(data.read_png(data.run_dir(run, ds, "sod") / f"{id_}.png"), data.load_gt(ds, id_))


def check_adapters(pool):
    """No stored maps exist for the adapted SAMs: their first runs, re-run on all of DUTS-TE by gpu.sbatch, must give
    the DUTS-TE F^max of their training-time results (results/samft_ref/<tag>.json, copied from code_dec9)."""
    out = {}
    ids = data.list_ids("DUTS-TE")
    for t in ("samba_oof_samft", "samba_oof_samft_lora_s0"):
        ref = json.loads((ROOT / "results" / "samft_ref" / f"{t}.json").read_text())["test"]["DUTS-TE"]["Fmax"]
        f = float(np.mean(pool.map(partial(_curve, run=t, ds="DUTS-TE"), ids, chunksize=16), axis=0).max())
        print(f"check {t} DUTS-TE F^max {f:.5f} against training-time {ref:.5f}", flush=True)
        assert abs(f - ref) < 1e-3, (t, f, ref)
        out[t] = {"Fmax": f, "ref": ref}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--sets", nargs="+", default=HELDOUT, help="held-out sets (Dec 25: THUR15K via dec24_thur_run.py)")
    ap.add_argument("--no-check", action="store_true", help="skip the check set and the adapters' check (done Dec 23)")
    ap.add_argument("--out-name", default="heldout.json")
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    res = {"b": args.b, "models": {}}
    with Pool(args.workers) as pool:
        if not args.no_check:
            res["check_adapters"] = check_adapters(pool)
        for m, runs in RUNS.items():
            votes = {suf: load_vote_model(m, p) for suf, p in PROMPTS.items()}
            res["models"][m] = {}
            for ds in ([] if args.no_check else [CHK]) + args.sets:
                ids = data.list_ids(ds)
                scores = {suf: pipeline.load_scores(m, ds, p) for suf, p in PROMPTS.items()}
                R = pool.map(partial(_image, m=m, ds=ds, votes=votes, scores=scores, runs=runs), ids, chunksize=4)
                if ds == CHK:
                    ck = sorted({k for r in R for k in r if k.startswith("chk_")})
                    for k in ck:                              # a reference exists for all ids or for none
                        assert all(k in r for r in R), k
                    chk = {k: float(np.mean([r[k] for r in R])) for k in ck}
                    worst = {k: (float(np.max([r[k] for r in R])) if k.endswith("mad") else float(np.min([r[k] for r in R])))
                             for k in chk}
                    print(m, "check", json.dumps({k: round(v, 4) for k, v in chk.items()}), flush=True)
                    assert chk["chk_sod_mad"] <= 1.0, chk
                    assert chk["chk_sam_iou"] >= 0.98, chk
                    assert chk["chk_vote_agree"] >= 0.99, chk
                    for k, v in chk.items():
                        if k.endswith("_mad") and k != "chk_sod_mad":
                            assert v <= 4.0, (k, v)
                    res["models"][m]["check"] = {"mean": chk, "worst": worst, "n": len(ids)}
                    continue
                keys = [k for k in R[0] if not k.startswith("chk_")]
                C = {k: np.stack([r[k] for r in R]) for k in keys}                      # n x 256
                F = {k: float(C[k].mean(0).max()) for k in keys}
                n = len(ids)
                rng = np.random.default_rng(0)
                idx = rng.integers(0, n, size=(args.b, n))
                pick = rng.integers(0, 3, size=args.b)                                  # nested: one run per resample
                fb = {k: np.array([C[k][ix].mean(0).max() for ix in idx]) for k in keys}
                rec = {"n": n, "Fmax": F, "gain": {}, "gain_ci": {}}
                for k in keys:
                    if k == "sod":
                        continue
                    rec["gain"][k] = F[k] - F["sod"]
                    rec["gain_ci"][k] = ci(fb[k] - fb["sod"])
                for group, tags in runs.items():
                    if len(tags) == 3:
                        g = [rec["gain"][f"{group}_{j}"] for j in range(3)]
                        nested = np.array([fb[f"{group}_{pick[i]}"][i] - fb["sod"][i] for i in range(args.b)])
                        rec["gain"][group + "_mean"] = float(np.mean(g))
                        rec["gain_ci"][group + "_nested"] = ci(nested)
                for suf in PROMPTS:
                    og = F["oracle" + suf] - F["sod"]
                    rec["share_vote" + suf] = (F["vote" + suf] - F["sod"]) / og
                rec["share_head"] = (F["head_0"] - F["sod"]) / (F["oracle"] - F["sod"])
                res["models"][m][ds] = rec
                print(f"{m} {ds} n={n} sod {F['sod']:.4f} | " + " ".join(
                    f"{k} {rec['gain'][k]:+.4f} [{rec['gain_ci'][k][0]:+.4f},{rec['gain_ci'][k][1]:+.4f}]"
                    for k in keys if k != "sod") + f" | share vote {rec['share_vote']:.1%} head {rec['share_head']:.1%}",
                      flush=True)
                for group in runs:
                    if group + "_mean" in rec["gain"]:
                        print(f"   {group} mean {rec['gain'][group + '_mean']:+.4f} nested "
                              f"[{rec['gain_ci'][group + '_nested'][0]:+.4f}, {rec['gain_ci'][group + '_nested'][1]:+.4f}]",
                              flush=True)
    od = ROOT / "results" / "dec23_heldout"
    od.mkdir(parents=True, exist_ok=True)
    (od / args.out_name).write_text(json.dumps(res, indent=1))
    print("check", "skipped" if args.no_check else f"ok on {CHK}", "; wrote", od / args.out_name)


if __name__ == "__main__":
    main()
