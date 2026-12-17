"""Dec 18 (CVIU reviews: does the paper's mask prompt sell SAM short?): the vote and SAM's most confident mask with the
box of the thresholded SOD map added to the zoom-in prompt (run_sam.py mask_zoom_box, mask_zoom_logit_box), against the
SOD map and the paper's vote (mask_zoom), on the five benchmarks and SOC-Val.

Per benchmark and image, F curves (metrics.f_curve, all images, an empty GT scoring a zero curve):
  sod            the SOD map (output/<sod>/<ds>/sod)
  vote_paper     the paper's vote (fusion2.fuse2 on the mask_zoom masks with the paper's tune2 json)
  conf_paper     SAM's most confident mask of the paper's prompt (pipeline "sam_conf", Table 1 "SOD + SAM")
  vote_<V>       for each variant V=PROMPT:JSON, the vote retuned on that prompt's masks (tune2.py, the paper's search)
  conf_<V>       SAM's most confident mask of that prompt (naive)
Paired bootstrap over images exactly as scripts/bootstrap_ci.py (2000 resamples, idx b x n): one rng(0) drawn per
benchmark over the five benchmarks in the paper's order, and a fresh rng(0) for SOC-Val (the SOC job ran bootstrap_ci.py
on SOC-Val alone), so vote_paper - sod reproduces the paper's intervals (--check-boot).
Differences (F^max): vote_paper-sod, conf_paper-sod, and per variant vote_V-sod (gain), vote_V-vote_paper,
conf_V-sod, conf_V-conf_paper.

Checks: --expect DATASET SOD VOTE CONF asserts the F^max of sod, vote_paper and conf_paper to 1e-9 (Table 1 /
tab:main, results/bootstrap/table1_marks.json and eval_<sod>_zoom_naive.json; SOC: eval_<sod>_soc.json);
--check-boot DATASET=<bootstrap_ci json> asserts n, the gain and its interval against "gc-sod/<DATASET>".

  python -I scripts/dec18_box_eval.py --sod-model samba --paper <tune2 json> \
      --variant P1=mask_zoom_box:<tune2 json> P2=mask_zoom_logit_box:<tune2 json> --workers 32 --tag samba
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

OUT = Path(__file__).resolve().parents[1] / "results" / "dec18_boxprompt"


def _image(id_, ds, sod_model, runs, scores):
    """F curves (sod, then vote and conf per run) of one image; runs[0] is the paper's prompt."""
    out = []
    for j, (name, prompt, model, params) in enumerate(runs):
        inp = pipeline.load_inputs(sod_model, ds, prompt, id_, scores[prompt])
        gt = inp["gt"].astype(bool)
        if j == 0:
            out.append(metrics.f_curve(inp["sod"], gt))
        out.append(metrics.f_curve(fuse2(prepare(inp), *model, params), gt))
        out.append(metrics.f_curve(inp["sam"][int(np.argmax(inp["scores"]))].astype(np.uint8) * 255, gt))
    return np.asarray(out, dtype=np.float64)


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def check_tune_json(r, path, sod_model, prompt):
    assert r["prompt"] == prompt and tuple(r["model"]) == ("linear", "paper", "binary"), (path, r["prompt"], r["model"])
    assert r["args"]["sod_model"] == sod_model, (path, r["args"]["sod_model"])
    assert r["args"]["datasets"] == data.TUNE_DATASETS_ALL and r["args"]["tune_half"] == "all", path
    assert (r["args"]["n_random"], r["args"]["rounds"], r["args"]["n_refine"], r["args"]["seed"]) == (300, 2, 80, 0), path
    assert r["args"].get("limit") is None and r["args"].get("resample") is None and not r["args"].get("sod_float"), path
    assert not r.get("neg_prompt") and not r.get("band") and not r.get("sod_model2"), path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", required=True)
    ap.add_argument("--paper", required=True, help="the paper's tune2 json (mask_zoom)")
    ap.add_argument("--variant", nargs="+", required=True, help="NAME=PROMPT:<tune2 json>")
    ap.add_argument("--datasets", nargs="+", default=data.EVAL_DATASETS + ["SOC-Val"])
    ap.add_argument("--expect", nargs=4, action="append", default=[], metavar=("DATASET", "SOD", "VOTE", "CONF"))
    ap.add_argument("--check-boot", nargs="*", default=[], help="DATASET=<bootstrap_ci json with gc-sod/DATASET>")
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=None, help="first N ids per benchmark (smoke tests)")
    ap.add_argument("--no-json-check", action="store_true", help="smoke tests: tune2 jsons of a tiny search")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    P = json.loads(Path(args.paper).read_text())
    check_tune_json(P, args.paper, args.sod_model, "mask_zoom")
    runs = [("paper", "mask_zoom", tuple(P["model"]), P["params"])]
    jsons = {"paper": args.paper}
    for v in args.variant:
        name, rest = v.split("=", 1)
        prompt, path = rest.split(":", 1)
        r = json.loads(Path(path).read_text())
        if args.no_json_check:
            assert r["prompt"] == prompt, (path, r["prompt"])
        else:
            check_tune_json(r, path, args.sod_model, prompt)
        runs.append((name, prompt, tuple(r["model"]), r["params"]))
        jsons[name] = path
    curves = ["sod"] + [f"{k}_{n}" for n, *_ in runs for k in ("vote", "conf")]
    col = {c: j for j, c in enumerate(curves)}
    diffs = [("vote_paper", "sod"), ("conf_paper", "sod")]
    for n, *_ in runs[1:]:
        diffs += [(f"vote_{n}", "sod"), (f"vote_{n}", "vote_paper"), (f"conf_{n}", "sod"), (f"conf_{n}", "conf_paper")]
    for n, prompt, model, params in runs:
        print(f"{n:6s} {prompt:20s} {model} {params}", flush=True)
    expect = {d: tuple(map(float, v)) for d, *v in args.expect}
    boot_ref = {}
    for c in args.check_boot:
        d, p = c.split("=", 1)
        boot_ref[d] = json.loads(Path(p).read_text())[f"gc-sod/{d}"]
    assert args.limit is None or not (boot_ref or expect), "the checks need the full benchmarks"

    rng5 = np.random.default_rng(0)       # the five benchmarks, in order (bootstrap_ci.py / bootstrap/<sod>.json)
    out = {"sod_model": args.sod_model, "jsons": jsons, "params": {n: p for n, _, _, p in runs},
           "prompts": {n: pr for n, pr, _, _ in runs}, "b": args.b, "limit": args.limit, "datasets": {}}
    checked = []
    with Pool(args.workers) as pool:
        for ds in args.datasets:
            rng = rng5 if ds in data.EVAL_DATASETS else np.random.default_rng(0)
            ids = data.list_ids(ds)[:args.limit]
            scores = {pr: pipeline.load_scores(args.sod_model, ds, pr) for _, pr, _, _ in runs}
            C = np.stack(pool.map(partial(_image, ds=ds, sod_model=args.sod_model, runs=runs, scores=scores),
                                  ids, chunksize=8))                                    # n x curves x 256
            n = len(ids)
            f0 = C.mean(0).max(-1)
            idx = rng.integers(0, n, size=(args.b, n))
            fb = np.stack([C[ix].mean(0).max(-1) for ix in idx])                        # b x curves
            rec = {"n": n, "Fmax": {c: float(f0[j]) for j, c in enumerate(curves)}}
            for a, b in diffs:
                d = fb[:, col[a]] - fb[:, col[b]]
                rec[f"{a}-{b}"] = {"diff": float(f0[col[a]] - f0[col[b]]), "ci": ci(d), "p_gt0": float((d > 0).mean())}
            print(f"{ds:10s} n={n} " + " ".join(f"{c} {f0[j]:.4f}" for j, c in enumerate(curves)), flush=True)
            for a, b in diffs:
                r = rec[f"{a}-{b}"]
                print(f"{'':10s} {a + '-' + b:24s} {r['diff']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] "
                      f"P(>0)={r['p_gt0']:.3f}" + (" *" if r["ci"][0] > 0 or r["ci"][1] < 0 else ""), flush=True)
            if ds in expect:
                es, ev, ec = expect[ds]
                got = (rec["Fmax"]["sod"], rec["Fmax"]["vote_paper"], rec["Fmax"]["conf_paper"])
                assert all(abs(g - e) < 1e-9 for g, e in zip(got, (es, ev, ec))), \
                    ("does not reproduce the paper's F^max", ds, got, (es, ev, ec))
                checked.append(f"expect {ds} sod {es:.9f} vote {ev:.9f} conf {ec:.9f}")
            if ds in boot_ref:
                ref, mine = boot_ref[ds], rec["vote_paper-sod"]
                assert ref["n"] == n, ("n differs from the paper's", ds, ref["n"], n)
                assert abs(ref["F_diff"] - mine["diff"]) < 1e-9, ("gain differs from the paper's", ds)
                assert np.allclose(ref["F_ci"], mine["ci"], atol=1e-9, rtol=0), \
                    ("interval differs from the paper's bootstrap", ds, ref["F_ci"], mine["ci"])
                checked.append(f"boot {ds} n={n} gain {ref['F_diff']:+.6f} ci [{ref['F_ci'][0]:+.6f}, {ref['F_ci'][1]:+.6f}]")
            out["datasets"][ds] = rec
    out["checked"] = checked
    print("checks passed:\n  " + "\n  ".join(checked) if checked else "checks passed: none", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = args.tag + (f"_lim{args.limit}" if args.limit else "")
    (OUT / f"eval_{tag}.json").write_text(json.dumps(out, indent=1))
    print("wrote", OUT / f"eval_{tag}.json", flush=True)


if __name__ == "__main__":
    main()
