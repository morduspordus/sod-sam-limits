"""Outline analyses requested by the Dec 11 reviews (TPAMI W2, IJCV W2/W3/Q1/Q2/Q4/Q8), from review2.py records.

Records: results/review2/<tag>/<sod>_<ds>.pkl, written by
  review2.py --sod-model <sod> --prompt mask_zoom        --out-tag p      --extra <name=model ...> --head-mean
  review2.py --sod-model <sod> --prompt mask_zoom_binary --out-tag binary
  review2.py --sod-model <sod> --prompt mask_zoom_logit  --out-tag logit
Thresholds of the soft maps and of SAM's probability maps are chosen on the tuning images (data.TUNE_DATASETS) per
map and measure, as review2.py --report does for Table 6. Paired differences over the benchmark images with a
non-empty ground truth, 95% intervals over 2000 resamples (rng 0), as outline_ci.py.

  enc     per prompt encoding (tag): SOD map tuned and at 1/2, SAM's most confident mask, its probability map and
          the mean probability map (tuned); pmean_tuned - sod_tuned, pmean_tuned - sod_t128, conf - sod_t128
  rule    "SOD mask at 1/2 or >= 2 SAM masks" minus the SOD mask at 1/2: tIoU, BF, BF precision, BF recall
  bfsplit BF precision and recall of SAM's maps minus those of the SOD map (most confident mask vs SOD at 1/2,
          mean probability map vs SOD map at their BF-tuned thresholds)
  head    the head's three runs and the mean of their maps: tuned tIoU/BF, and minus the SOD map (tuned)
  extra   every further soft map (e.g. fine-tuned decoders) at 1/2 minus the SOD map at 1/2

  python -I scripts/dec12_outline.py --tags p binary logit --out results/review2/dec12_outline.json
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from sodsam import data

R2 = Path(__file__).resolve().parents[1] / "results" / "review2"
THRESHOLDS = (32, 64, 96, 128, 160, 192, 208, 221, 232, 243, 250)
MEAS = ("tiou5", "bf", "bf_p", "bf_r")


def load(tag, m, ds):
    p = R2 / tag / f"{m}_{ds}.pkl"
    if not p.exists():
        return None
    with open(p, "rb") as fh:
        return pickle.load(fh)


def ci(d, rng, b=2000):
    idx = rng.integers(0, len(d), size=(b, len(d)))
    boot = d[idx].mean(1)
    return {"mean": float(d.mean()), "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def val(r, key, t, meas):
    b = r["bnd"][key]
    return (b[t] if t is not None else b)[meas]


def tune_thresholds(tag, m, keys):
    tune = []
    for ds in data.TUNE_DATASETS:
        d = load(tag, m, ds)
        if d is not None:
            tune += [r for r in d["records"] if not r["gt_empty"]]
    out = {}
    for k in keys:
        rs = [r for r in tune if k in r["bnd"]]
        if not rs:
            continue
        out[k] = {meas: max(THRESHOLDS, key=lambda t: np.mean([val(r, k, t, meas) for r in rs]))
                  for meas in ("tiou5", "bf")}
        out[k]["n_tune"] = len(rs)
    return out


def fmt(x):
    return f"{x['mean']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["samba", "selfreformer"])
    ap.add_argument("--tags", nargs="+", default=["p", "binary", "logit"])
    ap.add_argument("--out", default=str(R2 / "dec12_outline.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {}
    for tag in args.tags:
        for m in args.models:
            sets = [ds for ds in data.EVAL_DATASETS if load(tag, m, ds) is not None]
            if not sets:
                print(f"-- {tag} {m}: no records", flush=True)
                continue
            r0 = next(r for r in load(tag, m, sets[0])["records"] if not r["gt_empty"])
            soft = sorted(k for k, v in r0["bnd"].items() if 128 in v)
            thr = tune_thresholds(tag, m, soft)
            R = res.setdefault(tag, {}).setdefault(m, {"thr_tuned": thr})
            print(f"== {tag} {m}: tuned thresholds {json.dumps({k: [v['tiou5'], v['bf']] for k, v in thr.items()})}",
                  flush=True)
            for ds in sets:
                recs = [r for r in load(tag, m, ds)["records"] if not r["gt_empty"]]
                out = {"n": len(recs)}

                def vec(key, t, meas, rs=recs):
                    if t == "tuned":
                        t = thr[key][meas if meas in ("tiou5", "bf") else "bf"]
                    return np.array([val(r, key, t, meas) for r in rs])

                # means
                mean = {}
                for k in soft:
                    if k not in recs[0]["bnd"]:
                        continue
                    for t in ("tuned", 128):
                        if t == "tuned" and k not in thr:
                            continue
                        for meas in MEAS:
                            mean[f"{k}_{t}_{meas}"] = float(vec(k, t, meas).mean())
                for k in ("sam_conf", "rule_major", "gc"):
                    if k in recs[0]["bnd"]:
                        for meas in MEAS:
                            mean[f"{k}_{meas}"] = float(vec(k, None, meas).mean())
                out["mean"] = mean
                # enc
                if "sam_pmean" in thr:
                    out["enc"] = {meas: {"pmean_tuned-sod_tuned": ci(vec("sam_pmean", "tuned", meas)
                                                                    - vec("sod", "tuned", meas), rng),
                                         "pmean_tuned-sod_t128": ci(vec("sam_pmean", "tuned", meas)
                                                                   - vec("sod", 128, meas), rng),
                                         "conf-sod_t128": ci(vec("sam_conf", None, meas) - vec("sod", 128, meas), rng),
                                         "p1_tuned-sod_tuned": ci(vec("sam_p1", "tuned", meas)
                                                                  - vec("sod", "tuned", meas), rng)}
                                  for meas in MEAS}
                # rule
                out["rule"] = {meas: ci(vec("rule_major", None, meas) - vec("sod", 128, meas), rng) for meas in MEAS}
                # head runs and their mean
                hk = [k for k in ("head", "head_s1", "head_s2", "head_mean") if k in thr and k in recs[0]["bnd"]]
                out["head"] = {k: {meas: ci(vec(k, "tuned", meas) - vec("sod", "tuned", meas), rng)
                                   for meas in ("tiou5", "bf")} for k in hk}
                # extra soft maps at 1/2 (e.g. decoders, which have no maps on the tuning sets)
                ek = [k for k in soft if k not in ("sod", "head", "head_s1", "head_s2", "head_mean", "sam_p1", "sam_pmean")
                      and k in recs[0]["bnd"]]
                out["extra"] = {}
                for k in ek:
                    rs = [r for r in recs if k in r["bnd"]]
                    if len(rs) != len(recs):
                        print(f"   {k}: {len(rs)} of {len(recs)} images", flush=True)
                    out["extra"][k] = {meas: ci(vec(k, 128, meas, rs) - vec("sod", 128, meas, rs), rng)
                                       for meas in MEAS}
                    out["extra"][k]["n"] = len(rs)
                R[ds] = out
                line = f"  {ds:9s}"
                if "enc" in out:
                    line += (f" pmean-sod tuned tIoU {fmt(out['enc']['tiou5']['pmean_tuned-sod_tuned'])}"
                             f" BF {fmt(out['enc']['bf']['pmean_tuned-sod_tuned'])}"
                             f" | conf-sod@.5 tIoU {fmt(out['enc']['tiou5']['conf-sod_t128'])}"
                             f" BF {fmt(out['enc']['bf']['conf-sod_t128'])}")
                line += f" | rule-sod@.5 tIoU {fmt(out['rule']['tiou5'])} BF {fmt(out['rule']['bf'])}"
                print(line, flush=True)
                if "enc" in out:
                    print(f"            BF P/R pmean-sod tuned {fmt(out['enc']['bf_p']['pmean_tuned-sod_tuned'])} / "
                          f"{fmt(out['enc']['bf_r']['pmean_tuned-sod_tuned'])}; conf-sod@.5 "
                          f"{fmt(out['enc']['bf_p']['conf-sod_t128'])} / {fmt(out['enc']['bf_r']['conf-sod_t128'])}; "
                          f"rule {fmt(out['rule']['bf_p'])} / {fmt(out['rule']['bf_r'])}", flush=True)
                for k, v in out["head"].items():
                    print(f"            {k:9s} - sod tuned: tIoU {fmt(v['tiou5'])} BF {fmt(v['bf'])}", flush=True)
                for k, v in out["extra"].items():
                    print(f"            {k:12s} - sod @.5: tIoU {fmt(v['tiou5'])} BF {fmt(v['bf'])} "
                          f"P {fmt(v['bf_p'])} R {fmt(v['bf_r'])}", flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
