"""Dec 15 (CVIU reviews): the vote's gain for Samba with the tuning variance included.

Stage 1 (tune2.py --resample k --seed k, k = 1..K): the paper's search on a with-replacement resample of the 5167
tuning images, with its own search seed. Stage 2 (this script, one benchmark per call): per image, the F curve of the
Samba map, of the paper's vote and of each re-tuned vote (metrics.f_curve, all images, an empty ground truth scoring a
zero curve, exactly as metrics.aggregate and Table 1). Checks: the paper's vote and the Samba map must reproduce the
F^max of results/tune2 / Table 1 (fuse_eval) to 1e-9 when --expect is given.

Summary (json): the full-benchmark gain of every re-tuned vote (min, max, mean, SD), and two paired bootstraps over
images (2000 resamples, rng 0): (a) the paper's vote only, (b) nested, each replicate drawing one re-tuned vote at
random together with the image resample. (b) is the interval with the tuning variance included.

  python -I scripts/dec15_retune_eval.py --dataset DUTS-TE --params <paper json> <rs json> ... --workers 32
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

OUT = Path(__file__).resolve().parents[1] / "results" / "dec15_retune"


def _image(id_, ds, params, model, scores, sod_model="samba"):
    inp = pipeline.load_inputs(sod_model, ds, "mask_zoom", id_, scores)
    gt = inp["gt"].astype(bool)
    x = prepare(inp)
    curves = [metrics.f_curve(inp["sod"], gt)]
    for th in params:
        curves.append(metrics.f_curve(fuse2(x, *model, th), gt))
    return np.stack(curves).astype(np.float64)


def fmax(c):
    return float(c.mean(0).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--params", nargs="+", required=True, help="first: the paper's vote; then the re-tuned votes")
    ap.add_argument("--expect", nargs=2, type=float, default=None, help="F^max of the Samba map and of the paper's vote")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--sod-model", default="samba", help="Dec 21: also VST++-B (vstpp); output <sod>_<dataset>.json")
    args = ap.parse_args()
    res = [json.loads(Path(p).read_text()) for p in args.params]
    for p, r in zip(args.params, res):                         # every vote must be this SOD model's, paper prompt
        assert r["args"]["sod_model"] == args.sod_model and r["prompt"] == "mask_zoom", p
    models = {tuple(r["model"]) for r in res}
    assert len(models) == 1, models
    model = models.pop()
    params = [r["params"] for r in res]
    ids = data.list_ids(args.dataset)[:args.limit]
    scores = pipeline.load_scores(args.sod_model, args.dataset, "mask_zoom")
    with Pool(args.workers) as pool:
        C = np.stack(pool.map(partial(_image, ds=args.dataset, params=params, model=model, scores=scores,
                                      sod_model=args.sod_model), ids,
                              chunksize=8))                      # images x (1 + P) x 256
    S, V = C[:, 0], C[:, 1:]
    f_sod, f_paper = fmax(S), fmax(V[:, 0])
    print(f"{args.dataset}: n={len(ids)} F^max Samba map {f_sod:.6f}, paper's vote {f_paper:.6f}", flush=True)
    if args.expect is not None:
        assert abs(f_sod - args.expect[0]) < 1e-9 and abs(f_paper - args.expect[1]) < 1e-9, \
            ("does not reproduce Table 1", f_sod, f_paper, args.expect)
    K = V.shape[1] - 1
    gains = np.array([fmax(V[:, 1 + k]) - f_sod for k in range(K)])
    rng = np.random.default_rng(0)
    n = len(ids)
    paper_b, nested_b = [], []
    for _ in range(args.b):
        idx = rng.integers(0, n, n)
        k = 1 + int(rng.integers(0, K)) if K else 0
        s = S[idx].mean(0).max()
        paper_b.append(V[idx, 0].mean(0).max() - s)
        nested_b.append(V[idx, k].mean(0).max() - s)
    pct = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    out = {"dataset": args.dataset, "n": n, "fmax_sod": f_sod, "fmax_paper_vote": f_paper,
           "gain_paper": f_paper - f_sod, "retuned_gains": gains.tolist(),
           "retuned": ({"min": float(gains.min()), "max": float(gains.max()), "mean": float(gains.mean()),
                        "sd": float(gains.std(ddof=1)) if K > 1 else 0.0} if K else
                       {"min": float("nan"), "max": float("nan"), "mean": float("nan"), "sd": float("nan")}),
           "boot_paper": pct(paper_b), "boot_nested": pct(nested_b),
           "nested_p_gt0": float(np.mean(np.array(nested_b) > 0)), "params": args.params}
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"_lim{args.limit}" if args.limit else ""
    pre = "" if args.sod_model == "samba" else f"{args.sod_model}_"
    out["sod_model"] = args.sod_model
    (OUT / f"{pre}{args.dataset}{tag}.json").write_text(json.dumps(out, indent=1))
    print(f"  paper gain {out['gain_paper']:+.4f} [{out['boot_paper'][0]:+.4f}, {out['boot_paper'][1]:+.4f}] | re-tuned "
          f"gains {out['retuned']['min']:+.4f}..{out['retuned']['max']:+.4f} (mean {out['retuned']['mean']:+.4f}, SD "
          f"{out['retuned']['sd']:.4f}) | nested [{out['boot_nested'][0]:+.4f}, {out['boot_nested'][1]:+.4f}] "
          f"P(>0) {out['nested_p_gt0']:.3f}", flush=True)


if __name__ == "__main__":
    main()
