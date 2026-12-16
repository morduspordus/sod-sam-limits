"""Dec 17 (CVIU reviews: is the vote's small gain for Samba an artifact of its 8-bit, saturated map?): the paper's vote
next to the vote retuned on Samba's unquantized maps (tune2.py --sod-float, logit clipped at --float-eps), with SAM's
masks unchanged (SAM is still prompted with the stored 8-bit map).

Per benchmark and image, four F curves (metrics.f_curve, all images, an empty GT scoring a zero curve):
  map8   the paper's Samba map (output/samba/<ds>/sod)
  mapf   the float map (pipeline.load_sod_float; f_curve min-max normalizes and truncates map * 255 as for any map)
  vote8  the paper's vote (fusion2.fuse2 with --paper json; no float input: exactly the paper's code path)
  votef  the float-retuned vote (--float json, its sod_float root and float_eps)
and the paired bootstrap over images exactly as scripts/bootstrap_ci.py (2000 resamples, idx of shape b x n): one rng(0)
drawn per benchmark over the five benchmarks in the paper's order, and a fresh rng(0) for SOC-Val (the SOC job ran
bootstrap_ci.py on SOC-Val alone). So vote8 - map8 must equal the paper's gc-sod intervals (--check-boot).
Differences reported (F^max): mapf-map8, vote8-map8, votef-mapf, votef-map8, votef-vote8, and the gain difference
(votef - mapf) - (vote8 - map8).

Checks: --expect DATASET MAP VOTE asserts the F^max of map8 and vote8 to 1e-9 (Table 1; SOC Table suppl_soc);
--check-boot DATASET=<bootstrap_ci json> asserts n, the gain and its interval against "gc-sod/<DATASET>".

  python -I scripts/dec17_float_eval.py --paper <tune2 json> --float <tune2 json, --sod-float> --workers 32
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

OUT = Path(__file__).resolve().parents[1] / "results" / "dec17_float"
CURVES = ["map8", "mapf", "vote8", "votef"]
DIFFS = {"mapf-map8": ((1, 1), (0, 1)), "vote8-map8": ((2, 1), (0, 1)), "votef-mapf": ((3, 1), (1, 1)),
         "votef-map8": ((3, 1), (0, 1)), "votef-vote8": ((3, 1), (2, 1))}


def _image(id_, ds, sod_model, paper, flt, scores):
    """4 x 256 F curves of one image (CURVES)."""
    inp = pipeline.load_inputs(sod_model, ds, "mask_zoom", id_, scores, sod_float=flt["root"], float_eps=flt["eps"])
    gt = inp["gt"].astype(bool)
    x8 = prepare({**inp, "sod_float": None})            # the paper's inputs: no float map anywhere
    xf = prepare(inp)
    assert not np.array_equal(x8["L"], xf["L"]) or inp["sod"].max() == 0, (ds, id_, "float L equals the 8-bit L")
    return np.asarray([metrics.f_curve(inp["sod"], gt), metrics.f_curve(inp["sod_float"] * 255.0, gt),
                       metrics.f_curve(fuse2(x8, *paper["model"], paper["params"]), gt),
                       metrics.f_curve(fuse2(xf, *flt["model"], flt["params"]), gt)], dtype=np.float64)


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", default="samba")
    ap.add_argument("--paper", required=True, help="the paper's tune2 json")
    ap.add_argument("--float", dest="flt", required=True, help="tune2 json of the vote tuned with --sod-float")
    ap.add_argument("--datasets", nargs="+", default=data.EVAL_DATASETS + ["SOC-Val"])
    ap.add_argument("--expect", nargs=3, action="append", default=[], metavar=("DATASET", "MAP", "VOTE"))
    ap.add_argument("--check-boot", nargs="*", default=[], help="DATASET=<bootstrap_ci json with gc-sod/DATASET>")
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=None, help="first N ids per benchmark (smoke tests)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="float_eval")
    args = ap.parse_args()

    P = json.loads(Path(args.paper).read_text())
    F = json.loads(Path(args.flt).read_text())
    for r, path in ((P, args.paper), (F, args.flt)):
        assert r["prompt"] == "mask_zoom" and tuple(r["model"]) == ("linear", "paper", "binary"), (path, r["model"])
        assert r["args"]["sod_model"] == args.sod_model, (path, r["args"]["sod_model"])
        assert r["args"]["datasets"] == data.TUNE_DATASETS_ALL and r["args"]["tune_half"] == "all", path
        assert (r["args"]["n_random"], r["args"]["rounds"], r["args"]["n_refine"], r["args"]["seed"]) == (300, 2, 80, 0), path
    assert "sod_float" not in P and P["args"].get("sod_float") is None, "the paper's json must not use float maps"
    assert F.get("sod_float"), "the float json carries no sod_float root"
    paper = {"model": tuple(P["model"]), "params": P["params"]}
    flt = {"model": tuple(F["model"]), "params": F["params"], "root": F["sod_float"], "eps": float(F["float_eps"])}
    print(f"paper params {P['params']}\nfloat params {F['params']} (root {flt['root']}, eps {flt['eps']:g})", flush=True)
    expect = {d: (float(m), float(v)) for d, m, v in args.expect}
    boot_ref = {}
    for c in args.check_boot:
        d, p = c.split("=", 1)
        boot_ref[d] = json.loads(Path(p).read_text())[f"gc-sod/{d}"]
    assert args.limit is None or not (boot_ref or expect), "the checks need the full benchmarks"

    rng5 = np.random.default_rng(0)                 # the five benchmarks, in order (bootstrap_ci.py / bootstrap/samba.json)
    out = {"paper_json": args.paper, "float_json": args.flt, "paper_params": P["params"], "float_params": F["params"],
           "float_root": flt["root"], "float_eps": flt["eps"], "b": args.b, "limit": args.limit, "datasets": {}}
    checked = []
    with Pool(args.workers) as pool:
        for ds in args.datasets:
            rng = rng5 if ds in data.EVAL_DATASETS else np.random.default_rng(0)
            ids = data.list_ids(ds)[:args.limit]
            scores = pipeline.load_scores(args.sod_model, ds, "mask_zoom")
            C = np.stack(pool.map(partial(_image, ds=ds, sod_model=args.sod_model, paper=paper, flt=flt, scores=scores),
                                  ids, chunksize=8))                                    # n x 4 x 256
            n = len(ids)
            f0 = C.mean(0).max(-1)                                                      # 4
            idx = rng.integers(0, n, size=(args.b, n))
            fb = np.stack([C[ix].mean(0).max(-1) for ix in idx])                        # b x 4
            rec = {"n": n, **{c: float(f0[j]) for j, c in enumerate(CURVES)}}
            for name, ((a, _), (b, _)) in DIFFS.items():
                d = fb[:, a] - fb[:, b]
                rec[name] = {"diff": float(f0[a] - f0[b]), "ci": ci(d), "p_gt0": float((d > 0).mean())}
            d = (fb[:, 3] - fb[:, 1]) - (fb[:, 2] - fb[:, 0])
            rec["gainf-gain8"] = {"diff": float((f0[3] - f0[1]) - (f0[2] - f0[0])), "ci": ci(d), "p_gt0": float((d > 0).mean())}
            print(f"{ds:10s} n={n} map8 {f0[0]:.4f} mapf {f0[1]:.4f} vote8 {f0[2]:.4f} votef {f0[3]:.4f}", flush=True)
            for k in list(DIFFS) + ["gainf-gain8"]:
                r = rec[k]
                print(f"{'':10s} {k:12s} {r['diff']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] P(>0)={r['p_gt0']:.3f}"
                      + (" *" if r["ci"][0] > 0 or r["ci"][1] < 0 else ""), flush=True)
            if ds in expect:
                em, ev = expect[ds]
                assert abs(rec["map8"] - em) < 1e-9 and abs(rec["vote8"] - ev) < 1e-9, \
                    ("does not reproduce the paper's F^max", ds, rec["map8"], rec["vote8"], em, ev)
                checked.append(f"expect {ds} map {em:.6f} vote {ev:.6f}")
            if ds in boot_ref:
                ref = boot_ref[ds]
                assert ref["n"] == n, ("n differs from the paper's", ds, ref["n"], n)
                assert abs(ref["F_diff"] - rec["vote8-map8"]["diff"]) < 1e-9, ("gain differs from the paper's", ds)
                assert np.allclose(ref["F_ci"], rec["vote8-map8"]["ci"], atol=1e-9, rtol=0), \
                    ("interval differs from the paper's bootstrap", ds, ref["F_ci"], rec["vote8-map8"]["ci"])
                checked.append(f"boot {ds} n={n} gain {ref['F_diff']:+.6f} ci [{ref['F_ci'][0]:+.6f}, {ref['F_ci'][1]:+.6f}]")
            out["datasets"][ds] = rec
    out["checked"] = checked
    print("checks passed:\n  " + "\n  ".join(checked) if checked else "checks passed: none", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = args.tag + (f"_lim{args.limit}" if args.limit else "")
    (OUT / f"{tag}.json").write_text(json.dumps(out, indent=1))
    print("wrote", OUT / f"{tag}.json", flush=True)


if __name__ == "__main__":
    main()
