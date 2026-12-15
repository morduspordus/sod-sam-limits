"""Dec 16 (CVIU review: is "strong" confounded with "recent architecture"?): the paper's vote, unchanged, for a weaker
Samba, the Samba model retrained on one half of DUTS-TR (fold A, epoch 50; SOD model "samba_halfA", tuned with the
paper's search on its own maps of the 5167 tuning images), next to the released Samba and SelfReformer.

Per run (name=<sod model>:<tune2 json>) and benchmark: per-image F curves (metrics.f_curve, all images, an empty GT
scoring a zero curve) of the SOD map and of the vote (fusion2.fuse2 with the json's model and parameters, as
fuse_eval / dec15_retune_eval), F^max of both, the gain, and the paired bootstrap of the gain over images exactly as
scripts/bootstrap_ci.py (2000 resamples, one rng(0) drawn per benchmark in the order given, idx of shape b x n), so
the released Samba's and SelfReformer's intervals must equal results/bootstrap/<model>.json "gc-sod" when all five
benchmarks run in the paper's order (--check-boot). --compare a-b: the same resamples give the interval of the
difference of the two runs' gains (both runs are scored on the same images).

Checks: --expect NAME DATASET MAP VOTE asserts the F^max of the SOD map and of the vote to 1e-9.

  python -I scripts/dec16_half_eval.py --runs half=samba_halfA:<json> samba=samba:<json> --compare half-samba \
      --check-boot samba=results/bootstrap/samba.json --workers 32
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

OUT = Path(__file__).resolve().parents[1] / "results" / "dec16_half"


def _image(id_, ds, runs):
    """runs x 2 (map, vote) x 256 F curves of one image."""
    out = []
    for sod_model, model, th, scores in runs:
        inp = pipeline.load_inputs(sod_model, ds, "mask_zoom", id_, scores)
        gt = inp["gt"].astype(bool)
        x = prepare(inp)
        out.append([metrics.f_curve(inp["sod"], gt), metrics.f_curve(fuse2(x, *model, th), gt)])
    return np.asarray(out, dtype=np.float64)


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="name=<sod model>:<tune2 result json>")
    ap.add_argument("--datasets", nargs="+", default=data.EVAL_DATASETS)
    ap.add_argument("--compare", nargs="*", default=[], help="a-b: interval of gain(a) - gain(b)")
    ap.add_argument("--expect", nargs=4, action="append", default=[], metavar=("NAME", "DATASET", "MAP", "VOTE"))
    ap.add_argument("--check-boot", nargs="*", default=[], help="name=<bootstrap_ci json with gc-sod entries>")
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=None, help="first N ids per benchmark (smoke tests)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="eval")
    args = ap.parse_args()

    names, specs = [], []
    for r in args.runs:
        name, rest = r.split("=", 1)
        sod_model, path = rest.split(":", 1)
        res = json.loads(Path(path).read_text())
        assert res["prompt"] == "mask_zoom" and tuple(res["model"]) == ("linear", "paper", "binary"), (path, res["model"])
        assert res["args"]["sod_model"] == sod_model, (path, res["args"]["sod_model"], sod_model)
        names.append(name)
        specs.append((sod_model, tuple(res["model"]), res["params"], path))
    for c in args.compare:
        assert all(x in names for x in c.split("-")), c
    expect = {(n, d): (float(m), float(v)) for n, d, m, v in args.expect}
    boot_ref = {}
    for c in args.check_boot:
        n, p = c.split("=", 1)
        boot_ref[n] = json.loads(Path(p).read_text())
    if boot_ref or expect:
        assert args.limit is None or not boot_ref, "--check-boot needs the full benchmarks"

    rng = np.random.default_rng(0)                    # as bootstrap_ci.py: one rng over the benchmarks in order
    out = {"runs": {n: {"sod_model": s[0], "params_json": s[3], "params": s[2]} for n, s in zip(names, specs)},
           "datasets": {}, "b": args.b, "limit": args.limit}
    checked = []
    with Pool(args.workers) as pool:
        for ds in args.datasets:
            ids = data.list_ids(ds)[:args.limit]
            runs = [(s[0], s[1], s[2], pipeline.load_scores(s[0], ds, "mask_zoom")) for s in specs]
            C = np.stack(pool.map(partial(_image, ds=ds, runs=runs), ids, chunksize=8))   # n x runs x 2 x 256
            n = len(ids)
            f0 = C.mean(0).max(-1)                                                     # runs x 2
            idx = rng.integers(0, n, size=(args.b, n))
            fb = np.stack([C[ix].mean(0).max(-1) for ix in idx])                       # b x runs x 2
            gb = fb[:, :, 1] - fb[:, :, 0]                                             # b x runs
            rec = {"n": n}
            for j, name in enumerate(names):
                g = float(f0[j, 1] - f0[j, 0])
                rec[name] = {"fmax_map": float(f0[j, 0]), "fmax_vote": float(f0[j, 1]), "gain": g,
                             "gain_ci": ci(gb[:, j]), "p_gain_gt0": float((gb[:, j] > 0).mean())}
                r = rec[name]
                print(f"{ds:10s} {name:8s} n={n} map {r['fmax_map']:.4f} vote {r['fmax_vote']:.4f} gain {g:+.4f} "
                      f"[{r['gain_ci'][0]:+.4f}, {r['gain_ci'][1]:+.4f}] P(>0)={r['p_gain_gt0']:.3f}", flush=True)
                if (name, ds) in expect:
                    em, ev = expect[name, ds]
                    assert abs(r["fmax_map"] - em) < 1e-9 and abs(r["fmax_vote"] - ev) < 1e-9, \
                        ("does not reproduce the paper's F^max", name, ds, r["fmax_map"], r["fmax_vote"], em, ev)
                    checked.append(f"expect {name} {ds}")
                if name in boot_ref:
                    ref = boot_ref[name][f"gc-sod/{ds}"]
                    assert ref["n"] == n, (name, ds, ref["n"], n)
                    assert abs(ref["F_diff"] - g) < 1e-9, ("gain differs from the paper's bootstrap", name, ds, ref["F_diff"], g)
                    assert np.allclose(ref["F_ci"], r["gain_ci"], atol=1e-9, rtol=0), \
                        ("interval differs from the paper's bootstrap", name, ds, ref["F_ci"], r["gain_ci"])
                    checked.append(f"boot {name} {ds}")
            for c in args.compare:
                a, b = (names.index(x) for x in c.split("-"))
                d = gb[:, a] - gb[:, b]
                rec[c] = {"gain_diff": rec[names[a]]["gain"] - rec[names[b]]["gain"], "ci": ci(d),
                          "p_gt0": float((d > 0).mean())}
                print(f"{ds:10s} {c:14s} gain difference {rec[c]['gain_diff']:+.4f} [{rec[c]['ci'][0]:+.4f}, "
                      f"{rec[c]['ci'][1]:+.4f}] P(>0)={rec[c]['p_gt0']:.3f}", flush=True)
            out["datasets"][ds] = rec
    out["checked"] = checked
    print("checks passed:", ", ".join(checked) if checked else "none", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = args.tag + (f"_lim{args.limit}" if args.limit else "")
    (OUT / f"{tag}.json").write_text(json.dumps(out, indent=1))
    print("wrote", OUT / f"{tag}.json", flush=True)


if __name__ == "__main__":
    main()
