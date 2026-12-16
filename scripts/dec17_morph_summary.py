"""Dec 17 CVIU review: summary of scripts/dec17_morph.py (contour convention test of Table tab:outline).

1. Reproduction: the unshifted (r = 0) benchmark means equal those of results/review2/dec12_outline_p.json (the
   numbers of Table tab:outline) to 1e-6 (asserted).
2. Tuned shift: for SAM's most confident mask (conf), SAM's mean probability map (pm) and the SOD map (sod), the
   thresholds are the paper's (tuned per measure on data.TUNE_DATASETS), then the disk erosion / dilation radius r in
   -6..6 that maximizes the mean measure on the same tuning images (non-empty GT), per map and measure (ties: the
   smallest |r|). On each benchmark (non-empty GT): SAM(0) - SOD(0), SAM(r*) - SOD(0), SAM(r*) - SOD(r*), and the gain of
   the shift for each map, paired bootstrap 95% intervals over images (2000 resamples, a fresh rng 0 for each
   comparison). Also, not a fair comparison, r chosen on the benchmark itself ("oracle r") for both.
3. Signed contour offset (positive = outside the GT): pooled over the contour pixels of a benchmark the median, mean
   and fraction outside, the same within 10 px of the GT contour, and the per-image mean offset SAM - SOD with CIs.

  .venv/Scripts/python -I scripts/dec17_morph_summary.py
"""
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from sodsam import data

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "results" / "dec17_morph" / "records"
OUT = ROOT / "results" / "dec17_morph"
MEAS = ("tiou5", "bf", "bf_p", "bf_r")
RADII = tuple(range(-6, 7))
R0 = RADII.index(0)
B = 2000


def load(m, ds):
    with open(REC / f"{m}_{ds}.pkl", "rb") as fh:
        d = pickle.load(fh)
    assert tuple(d["radii"]) == RADII and tuple(d["meas"]) == MEAS
    return [r for r in d["records"] if not r["gt_empty"]]


def ci(d):
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(d), size=(B, len(d)))
    boot = d[idx].mean(1)
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return {"mean": float(d.mean()), "ci": [lo, hi], "sig": bool(lo > 0 or hi < 0)}


def key(fam, meas):
    """The mask of a map family scored for a measure (BF precision / recall at the BF threshold, as dec12_outline)."""
    return fam if fam == "conf" else f"{fam}_{'tiou5' if meas == 'tiou5' else 'bf'}"


def arr(recs, fam, meas):
    """images x radii of one measure."""
    return np.stack([r["m"][key(fam, meas)][:, MEAS.index(meas)] for r in recs])


def best_r(curve):
    return RADII[max(range(len(RADII)), key=lambda i: (round(curve[i], 12), -abs(RADII[i])))]


def pooled(offs):
    v = np.concatenate([o["vals"] for o in offs]).astype(np.float64)
    c = np.concatenate([o["cnt"] for o in offs]).astype(np.float64)
    order = np.argsort(v)
    v, c = v[order], c[order]
    cum = np.cumsum(c)
    med = float(v[np.searchsorted(cum, cum[-1] / 2)])
    near = np.abs(v) <= 10
    cn = np.cumsum(c[near])
    return {"n_px": int(c.sum()), "median": med, "mean": float((v * c).sum() / c.sum()),
            "frac_out": float(c[v > 0].sum() / c.sum()), "frac_in": float(c[v < 0].sum() / c.sum()),
            "frac_zero": float(c[v == 0].sum() / c.sum()),
            "near10_median": float(v[near][np.searchsorted(cn, cn[-1] / 2)]),
            "near10_mean": float((v[near] * c[near]).sum() / c[near].sum()),
            "near10_frac_out": float(c[near & (v > 0)].sum() / c[near].sum())}


def fmt(x):
    return f"{x['mean']:+.4f} [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}]{'*' if x['sig'] else ' '}"


def main():
    paper = json.loads((ROOT / "results" / "review2" / "dec12_outline_p.json").read_text())["p"]
    res = {"radii": list(RADII), "note": "threshold as in the paper (tuned per measure), then r tuned on the tuning "
           "images per map and measure; r < 0 erosion, r > 0 dilation by a Euclidean disk"}
    for m in (sys.argv[1:] or ["samba", "selfreformer"]):
        with open(REC / f"{m}_{data.EVAL_DATASETS[0]}.pkl", "rb") as fh:
            thr = pickle.load(fh)["thr"]
        R = res[m] = {"thr": thr, "repro_max_abs_diff": 0.0}
        tune = [r for ds in data.TUNE_DATASETS for r in load(m, ds)]
        R["n_tune"] = len(tune)
        R["tune_curve"], R["r_tuned"] = {}, {}
        for fam in ("conf", "pm", "sod"):
            for meas in ("tiou5", "bf"):
                c = arr(tune, fam, meas).mean(0)
                R["tune_curve"][f"{fam}_{meas}"] = c.tolist()
                R["r_tuned"][f"{fam}_{meas}"] = best_r(c)
        print(f"== {m}: n_tune {len(tune)}; tuned r {R['r_tuned']}", flush=True)
        for k, c in R["tune_curve"].items():
            print(f"   tune {k:9s} " + " ".join(f"{x:.3f}" for x in c), flush=True)
        R["bench"] = {}
        for ds in data.EVAL_DATASETS:
            recs = load(m, ds)
            P = paper[m][ds]["mean"]
            # 1. reproduction of the unshifted numbers
            ref = {("conf", q): P[f"sam_conf_{q}"] for q in MEAS}
            ref.update({("pm", q): P[f"sam_pmean_tuned_{q}"] for q in MEAS})
            ref.update({("sod", q): P[f"sod_tuned_{q}"] for q in MEAS})
            for (fam, q), v in ref.items():
                d = abs(arr(recs, fam, q)[:, R0].mean() - v)
                R["repro_max_abs_diff"] = max(R["repro_max_abs_diff"], float(d))
                assert d < 1e-6, (m, ds, fam, q, d)
            out = {"n": len(recs), "mean": {}, "diff": {}}
            for meas in MEAS:
                rk = "bf" if meas != "tiou5" else "tiou5"
                a = {fam: arr(recs, fam, meas) for fam in ("conf", "pm", "sod")}
                rt = {fam: RADII.index(R["r_tuned"][f"{fam}_{rk}"]) for fam in a}
                ro = {fam: int(np.argmax(a[fam].mean(0))) for fam in a}
                for fam in a:
                    out["mean"][f"{fam}_{meas}"] = {"r0": float(a[fam][:, R0].mean()),
                                                    "r_tuned": float(a[fam][:, rt[fam]].mean()),
                                                    "r_oracle": RADII[ro[fam]],
                                                    "oracle": float(a[fam][:, ro[fam]].mean())}
                sod0, sodr, sodo = a["sod"][:, R0], a["sod"][:, rt["sod"]], a["sod"][:, ro["sod"]]
                D = {"sod_shift_gain": ci(sodr - sod0)}
                for s in ("conf", "pm"):
                    s0, sr, so = a[s][:, R0], a[s][:, rt[s]], a[s][:, ro[s]]
                    D[f"{s}0-sod0"] = ci(s0 - sod0)
                    D[f"{s}R-sod0"] = ci(sr - sod0)
                    D[f"{s}R-sodR"] = ci(sr - sodr)
                    D[f"{s}_shift_gain"] = ci(sr - s0)
                    D[f"{s}O-sodO"] = ci(so - sodo)
                out["diff"][meas] = D
            # 3. signed offsets of the unshifted masks
            out["offset"] = {}
            for k in ("conf", "pm_tiou5", "pm_bf", "sod_tiou5", "sod_bf"):
                offs = [r["off"][k] for r in recs if r["off"][k] is not None]
                po = pooled(offs)
                po["n_img"] = len(offs)
                po["img_mean_median"] = float(np.median([o["mean"] for o in offs]))
                out["offset"][k] = po
            out["offset_diff"] = {}
            for s, o in (("conf", "sod_bf"), ("pm_bf", "sod_bf"), ("conf", "sod_tiou5"), ("pm_tiou5", "sod_tiou5")):
                ok = [r for r in recs if r["off"][s] is not None and r["off"][o] is not None]
                for f in ("mean", "mean_near10", "out"):
                    d = np.array([r["off"][s][f] - r["off"][o][f] for r in ok])
                    d = d[np.isfinite(d)]
                    out["offset_diff"][f"{s}-{o}_{f}"] = {**ci(d), "n": int(d.size)}
            R["bench"][ds] = out
            print(f"-- {m} {ds} (n {len(recs)})", flush=True)
            for meas in ("tiou5", "bf"):
                Dm = out["diff"][meas]
                mm = out["mean"]
                print(f"  {meas:5s} means r0/rT: conf {mm['conf_'+meas]['r0']:.3f}/{mm['conf_'+meas]['r_tuned']:.3f} "
                      f"pm {mm['pm_'+meas]['r0']:.3f}/{mm['pm_'+meas]['r_tuned']:.3f} "
                      f"sod {mm['sod_'+meas]['r0']:.3f}/{mm['sod_'+meas]['r_tuned']:.3f}; oracle r conf/pm/sod "
                      f"{mm['conf_'+meas]['r_oracle']}/{mm['pm_'+meas]['r_oracle']}/{mm['sod_'+meas]['r_oracle']}",
                      flush=True)
                for s in ("conf", "pm"):
                    print(f"    {s:4s} S0-D0 {fmt(Dm[s+'0-sod0'])} SR-D0 {fmt(Dm[s+'R-sod0'])} SR-DR {fmt(Dm[s+'R-sodR'])}"
                          f" SO-DO {fmt(Dm[s+'O-sodO'])}", flush=True)
                print(f"    shift gains conf {fmt(Dm['conf_shift_gain'])} pm {fmt(Dm['pm_shift_gain'])} "
                      f"sod {fmt(Dm['sod_shift_gain'])}", flush=True)
            for k, po in out["offset"].items():
                print(f"  offset {k:9s} median {po['median']:+.2f} mean {po['mean']:+.2f} out {po['frac_out']:.3f} "
                      f"zero {po['frac_zero']:.3f} | <=10px median {po['near10_median']:+.2f} mean "
                      f"{po['near10_mean']:+.3f} out {po['near10_frac_out']:.3f}", flush=True)
            for k, v in out["offset_diff"].items():
                print(f"  offdiff {k:32s} {fmt(v)}", flush=True)
        print(f"   reproduction max |diff| {R['repro_max_abs_diff']:.2e}", flush=True)
    (OUT / "dec17_morph.json").write_text(json.dumps(res, indent=1))
    print("wrote", OUT / "dec17_morph.json")


if __name__ == "__main__":
    main()
