"""Dec 20 CVIU reviews: do the null controls of the vote (Table 3 / S8) also hold at beta^2 = 1?

Run with SODSAM_BETA2=1 (asserted): every F curve is then F_1. For Samba on the five benchmarks, per image the F curves
of the Samba map, of the vote tuned for beta^2 = 1 on SAM's masks (the paper's prompt, Table S4), and of the votes tuned
for beta^2 = 1 on each null "prompt" of make_null_prompts.py (null_ens2: SelfReformer, VSCode-S, VST++-B; null_perm: SAM's
masks of another image; null_tta: Samba's flipped and resized maps), each with its own tune2 json (fusion2.fuse2).
F^max per benchmark, and paired bootstrap over images (2000 resamples, one rng(0) over the five benchmarks in order) of
  sam - <null>, <null> - sod, sam - sod.
Check (asserted, 1e-9): F^max of the Samba map and of the beta^2 = 1 vote on SAM's masks reproduce results/eval_samba_beta1.json
(the evaluation behind Table S4), given with --ref.

  SODSAM_BETA2=1 python -I scripts/dec20_beta1_nulls.py --sam <json> --null ens2=null_ens2:<json> ... --ref <json>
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
SOD = "samba"


def _image(id_, ds, runs, scores):
    """F curves: the Samba map, then one per run (name, prompt, model, params)."""
    out = []
    for j, (name, prompt, model, params) in enumerate(runs):
        inp = pipeline.load_inputs(SOD, ds, prompt, id_, scores[prompt])
        if j == 0:
            out.append(metrics.f_curve(inp["sod"], inp["gt"].astype(bool)))
        m = fuse2(prepare(inp), *model, params)
        assert set(np.unique(m)) <= {0, 255}, (name, id_)
        out.append(metrics.f_curve(m, inp["gt"].astype(bool)))
    return np.asarray(out)


def load_run(name, prompt, path):
    r = json.loads(Path(path).read_text())
    a = r["args"]
    assert r["prompt"] == prompt and a["sod_model"] == SOD and a["tune_half"] == "all" and a["datasets"] == data.TUNE_DATASETS_ALL, path
    assert (a["n_random"], a["rounds"], a["n_refine"], a["seed"]) == (300, 2, 80, 0) and a.get("limit") is None, path
    assert not r.get("band") and r.get("objective", "fmax") == "fmax", path
    assert path.endswith("_beta1.json"), f"{path}: not a beta^2 = 1 tuning"
    return name, prompt, tuple(r["model"]), r["params"]


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sam", required=True, help="tune2 json of the beta^2 = 1 vote on SAM's masks (mask_zoom)")
    ap.add_argument("--null", nargs="+", required=True, help="NAME=PROMPT:<tune2 json of the beta^2 = 1 null vote>")
    ap.add_argument("--ref", required=True, help="results/eval_samba_beta1.json")
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=None, help="first N ids per benchmark (smoke test, no checks)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "results" / "dec20_beta1_nulls.json"))
    args = ap.parse_args()
    assert metrics.BETA2 == 1.0, "run with SODSAM_BETA2=1"
    runs = [load_run("sam", "mask_zoom", args.sam)]
    for v in args.null:
        name, rest = v.split("=", 1)
        prompt, path = rest.split(":", 1)
        runs.append(load_run(name, prompt, path))
    names = [r[0] for r in runs]
    for r in runs:
        print(f"{r[0]:6s} {r[1]:10s} {json.dumps(r[3])}", flush=True)
    ref = json.loads(Path(args.ref).read_text())["datasets"]
    ref_key = next(k for k in ref["DUTS-TE"] if k.endswith("_beta1.json"))
    assert Path(args.sam).name == Path(ref_key.split(":", 1)[1]).name, (args.sam, ref_key)
    rng = np.random.default_rng(0)
    out = {"beta2": metrics.BETA2, "runs": {r[0]: {"prompt": r[1], "params": r[3]} for r in runs}, "datasets": {}}
    with Pool(args.workers) as pool:
        for ds in data.EVAL_DATASETS:
            ids = data.list_ids(ds)[:args.limit]
            scores = {p: pipeline.load_scores(SOD, ds, p) for _, p, _, _ in runs}
            C = np.stack(pool.map(partial(_image, ds=ds, runs=runs, scores=scores), ids, chunksize=8))   # n x (1+runs) x 256
            n = len(ids)
            f = C.mean(0).max(-1)
            if args.limit is None:
                assert abs(f[0] - ref[ds]["sod"]["Fmax"]) < 1e-9, (ds, f[0], ref[ds]["sod"]["Fmax"])
                assert abs(f[1] - ref[ds][ref_key]["Fmax"]) < 1e-9, (ds, f[1], ref[ds][ref_key]["Fmax"])
            idx = rng.integers(0, n, size=(args.b, n))
            fb = np.stack([C[ix].mean(0).max(-1) for ix in idx])
            col = {"sod": 0, **{nm: j + 1 for j, nm in enumerate(names)}}
            rec = {"n": n, "Fmax": {k: float(f[j]) for k, j in col.items()}, "diff": {}}
            pairs = [("sam", "sod")] + [(nm, "sod") for nm in names[1:]] + [("sam", nm) for nm in names[1:]]
            for a, b in pairs:
                d = fb[:, col[a]] - fb[:, col[b]]
                rec["diff"][f"{a}-{b}"] = {"diff": float(f[col[a]] - f[col[b]]), "ci": ci(d)}
            out["datasets"][ds] = rec
            print(f"{ds:9s} n={n} F_1^max " + " ".join(f"{k} {v:.4f}" for k, v in rec["Fmax"].items()), flush=True)
            for k, v in rec["diff"].items():
                s = " *" if v["ci"][0] > 0 or v["ci"][1] < 0 else ""
                print(f"   {k:10s} {v['diff']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]{s}", flush=True)
    if args.limit is None:
        Path(args.out).write_text(json.dumps(out, indent=1))
        print("checks passed (Samba map and SAM vote reproduce", args.ref, ")\nwrote", args.out, flush=True)
    else:
        print("smoke: no checks, nothing written", flush=True)


if __name__ == "__main__":
    main()
