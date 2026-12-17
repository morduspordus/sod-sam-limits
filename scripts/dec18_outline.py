"""Dec 18 (CVIU reviews): the outline comparison of Table tab:outline / tab:suppl_outline_enc with the box of the
thresholded SOD map added to the zoom-in prompt. Records (results/review2/<tag>/<sod>_<ds>.pkl) from the cluster:
  review2.py --sod-model <sod> --prompt mask_zoom           --out-tag p18        (reproduction of the paper's records)
  review2.py --sod-model <sod> --prompt mask_zoom_box       --out-tag box        (P1: paper's encoding + box)
  review2.py --sod-model <sod> --prompt mask_zoom_logit_box --out-tag logit_box  (P2: 2 logit(s) + box)
on the five benchmarks and the tuning sets MSOD + MSRA-B1K (where dec12_outline.py tunes the thresholds).

Steps
  1  scripts/dec12_outline.py --tags p, unchanged, must give results/review2/dec12_outline_p.json exactly (the report of
     Table tab:outline and tab:suppl_outline_enc (a), (e)); the logit tag's means must equal
     results/review2/dec12_outline_cluster.json (Table tab:outline last row; its intervals came after the binary tag's)
  2  the p18 records, rerun on the cluster, must equal the paper's p records for sod, sam_conf, sam_p1 and sam_pmean
  3  scripts/dec12_outline.py --tags box logit_box (fresh rng 0): pmean_tuned - sod_tuned, conf - sod_t128, ...
  4  here (rng 0, 2000 resamples, images with a non-empty GT): per tag p, logit, box, logit_box, SAM's most confident
     mask minus the SOD map at its tuned thresholds (conf - sod_tuned), and the mean probability map minus the SOD
     map, both tuned (as step 3; repeated so that all tags share one table)

  python -I scripts/dec18_outline.py
"""
import json
import pickle
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np

import dec12_outline as d12
from sodsam import data

R2 = ROOT / "results" / "review2"
OUT = ROOT / "results" / "dec18_boxprompt"
MODELS = ["samba", "selfreformer"]
KEYS = ("sod", "sam_conf", "sam_p1", "sam_pmean")


def run_dec12(tags, out):
    subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "dec12_outline.py"), "--tags", *tags, "--out", str(out)],
                   check=True)
    return json.loads(Path(out).read_text())


def same(a, b, path="", tol=0.0):
    """Deep equality of two json trees (floats within tol); returns the first difference or None."""
    if isinstance(a, dict):
        if set(a) != set(b):
            return f"{path}: keys {sorted(set(a) ^ set(b))}"
        for k in a:
            r = same(a[k], b[k], f"{path}/{k}", tol)
            if r:
                return r
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length"
        for i, (x, y) in enumerate(zip(a, b)):
            r = same(x, y, f"{path}[{i}]", tol)
            if r:
                return r
        return None
    if isinstance(a, float) or isinstance(b, float):
        return None if abs(a - b) <= tol else f"{path}: {a} != {b}"
    return None if a == b else f"{path}: {a} != {b}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    checks = []
    # 1: the paper's report from the paper's records
    rep_p = run_dec12(["p"], OUT / "repro_dec12_outline_p.json")
    diff = same(json.loads((R2 / "dec12_outline_p.json").read_text()), rep_p)
    assert diff is None, ("dec12_outline --tags p does not reproduce dec12_outline_p.json", diff)
    checks.append("dec12_outline --tags p == results/review2/dec12_outline_p.json (exact)")
    rep_l = run_dec12(["logit"], OUT / "repro_dec12_outline_logit.json")
    ref_l = json.loads((R2 / "dec12_outline_cluster.json").read_text())["logit"]
    for m in MODELS:
        assert ref_l[m]["thr_tuned"] == rep_l["logit"][m]["thr_tuned"], ("logit thresholds", m)
        for ds in data.EVAL_DATASETS:
            assert same(ref_l[m][ds]["mean"], rep_l["logit"][m][ds]["mean"]) is None, ("logit means", m, ds)
            for meas, v in ref_l[m][ds]["enc"].items():
                for k, x in v.items():
                    assert x["mean"] == rep_l["logit"][m][ds]["enc"][meas][k]["mean"], ("logit enc", m, ds, meas, k)
    checks.append("dec12_outline --tags logit: thresholds and all means == dec12_outline_cluster.json logit (exact)")
    # 2: the rerun records of the paper's prompt
    for m in MODELS:
        for ds in data.EVAL_DATASETS + data.TUNE_DATASETS:
            a, b = d12.load("p", m, ds), d12.load("p18", m, ds)
            assert a is not None and b is not None, ("records missing", m, ds)
            assert a["thr"] == b["thr"] and len(a["records"]) == len(b["records"]), (m, ds)
            for ra, rb in zip(a["records"], b["records"]):
                assert ra["id"] == rb["id"] and ra["gt_empty"] == rb["gt_empty"], (m, ds, ra["id"])
                if ra["gt_empty"]:
                    continue
                for k in KEYS:
                    if k in ra["bnd"] or k in rb["bnd"]:
                        dd = same(ra["bnd"][k], rb["bnd"][k])
                        assert dd is None, ("p18 record differs from p", m, ds, ra["id"], k, dd)
            checks.append(f"p18 == p records ({', '.join(KEYS)}) {m} {ds} n={len(a['records'])}")
    # 3: the new prompts through dec12_outline.py, unchanged
    rep_new = run_dec12(["box", "logit_box"], OUT / "outline_dec12.json")
    # 4: one table for all tags, fresh rng 0
    rng = np.random.default_rng(0)
    res = {"checks": checks, "tags": {}}
    for tag in ("p", "logit", "box", "logit_box"):
        for m in MODELS:
            thr = d12.tune_thresholds(tag, m, ["sod", "sam_p1", "sam_pmean"])
            R = res["tags"].setdefault(tag, {}).setdefault(m, {"thr_tuned": thr})
            for ds in data.EVAL_DATASETS:
                recs = [r for r in d12.load(tag, m, ds)["records"] if not r["gt_empty"]]

                def vec(key, t, meas):
                    if t == "tuned":
                        t = thr[key][meas]
                    return np.array([d12.val(r, key, t, meas) for r in recs])
                o = {"n": len(recs)}
                for meas in ("tiou5", "bf"):
                    o[meas] = {"sod_tuned": float(vec("sod", "tuned", meas).mean()),
                               "sod_t128": float(vec("sod", 128, meas).mean()),
                               "conf": float(vec("sam_conf", None, meas).mean()),
                               "pmean_tuned": float(vec("sam_pmean", "tuned", meas).mean()),
                               "conf-sod_tuned": d12.ci(vec("sam_conf", None, meas) - vec("sod", "tuned", meas), rng),
                               "pmean_tuned-sod_tuned": d12.ci(vec("sam_pmean", "tuned", meas)
                                                               - vec("sod", "tuned", meas), rng)}
                R[ds] = o
                print(f"{tag:9s} {m:12s} {ds:9s} " + " | ".join(
                    f"{meas} conf-sod {d12.fmt(o[meas]['conf-sod_tuned'])} pmean-sod {d12.fmt(o[meas]['pmean_tuned-sod_tuned'])}"
                    for meas in ("tiou5", "bf")), flush=True)
    # step 3's pmean - sod means must equal step 4's (same thresholds, same records)
    for tag in ("box", "logit_box"):
        for m in MODELS:
            for ds in data.EVAL_DATASETS:
                for meas in ("tiou5", "bf"):
                    a = rep_new[tag][m][ds]["enc"][meas]["pmean_tuned-sod_tuned"]["mean"]
                    b = res["tags"][tag][m][ds][meas]["pmean_tuned-sod_tuned"]["mean"]
                    assert abs(a - b) < 1e-12, (tag, m, ds, meas, a, b)
    checks.append("step 4 pmean - sod means == dec12_outline.py's for box, logit_box")
    (OUT / "outline.json").write_text(json.dumps(res, indent=1))
    print("checks passed:\n  " + "\n  ".join(checks))
    print("wrote", OUT / "outline.json")


if __name__ == "__main__":
    main()
