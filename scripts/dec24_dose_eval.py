"""Dec 24 (review dec24e M5): scripts/dec23_obj_eval.py for the dose-response levels samba_{obj,col}_fNNN
(scripts/dec24_dose_degrade.py); the check is against results/dec24_dose/degrade_<tag>.json, output
results/dec24_dose/eval_<tag>.json. Otherwise unchanged.

Dec 23 (draft7 review e, major 4): the vote and the per-image oracle with the paper's prompt (mask_zoom) for an SOD
model whose vote was tuned with the paper's search, here samba_obj (Samba's maps degraded with object-like errors to
SelfReformer's F^max, scripts/dec23_degrade_samba.py). Adapted from scripts/dec21_p2_models.py (box prompt).

Per benchmark image the F curves (metrics.f_curve) of
  sod      the SOD map
  vote     the vote tuned on this model's mask_zoom masks (fusion2.fuse2, the tune2 json's model and parameters)
  oracle   per image, with the ground truth, the best of the SOD map and SAM's three masks (ties to the SOD map),
           exactly as scripts/dec18_headroom.py (oracle_all)
Per benchmark: F^max of each, the vote's gain with a paired bootstrap interval (2000 resamples, rng(0)), the oracle's
gain, the vote's share of it, and the oracle's gain as a share of the loss 1 - F^max.

Checks (asserted, 1e-9): for a model in results/dec18_headroom/headroom.json (run it on samba as the check of this
code), sod, vote and oracle reproduce that file; for samba_obj, sod reproduces results/dec23_degrade_samba/degrade.json.

  python -I scripts/dec23_obj_eval.py --sod-model samba_obj --tune-json <tune2 json> --workers 30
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
OUT = ROOT / "results" / "dec24_dose"
P = "mask_zoom"
CURVES = ("sod", "vote", "oracle")


def _best(cs):
    return cs[int(np.argmax([c.max() for c in cs]))]          # ties go to the first (the SOD map)


def _image(id_, sod_model, ds, model, params, scores):
    gt = data.load_gt(ds, id_)
    sod = data.read_png(data.run_dir(sod_model, ds, "sod") / f"{id_}.png")
    c_sod = metrics.f_curve(sod, gt)
    d = data.run_dir(sod_model, ds, f"sam_{P}")
    masks = [(data.read_png(d / f"{id_}_{k}.png") > 0).astype(np.uint8) * 255 for k in (1, 2, 3)]
    c_sam = [metrics.f_curve(m, gt) for m in masks]
    inp = pipeline.load_inputs(sod_model, ds, P, id_, scores)
    assert np.array_equal(inp["sod"], sod)
    for k in range(3):                                         # the vote sees the same three masks as the oracle
        assert np.array_equal(inp["sam"][k].astype(bool), masks[k] > 0), (ds, id_, k)
    vote = fuse2(prepare(inp), *model, params)
    assert set(np.unique(vote)) <= {0, 255}, (ds, id_)
    return np.stack([c_sod, metrics.f_curve(vote, gt), _best([c_sod] + c_sam)]).astype(np.float64)


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", required=True)
    ap.add_argument("--tune-json", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=None, help="first N ids per benchmark (smoke test, no checks, no output)")
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3, "beta^2 must be 0.3 (unset SODSAM_BETA2)"
    m = args.sod_model
    tj = json.loads(Path(args.tune_json).read_text())
    a = tj["args"]
    assert tj["prompt"] == P and a["sod_model"] == m and tj["tune"]["n"] == 5167, "not the paper-prompt vote of this model"
    assert a["tune_half"] == "all" and a["datasets"] == data.TUNE_DATASETS_ALL and a.get("limit") is None, a
    assert (a["n_random"], a["rounds"], a["n_refine"], a["seed"]) == (300, 2, 80, 0), a
    assert (a["unary"], a["pairwise"], a["output"]) == ("linear", "paper", "binary"), a
    assert not tj.get("band") and tj.get("objective", "fmax") == "fmax" and not str(args.tune_json).endswith("_beta1.json")
    model, params = tuple(tj["model"]), tj["params"]
    head = json.loads((ROOT / "results" / "dec18_headroom" / "headroom.json").read_text())
    ref = head.get(m)
    deg = json.loads((OUT / f"degrade_{m}.json").read_text())
    out = {"sod_model": m, "tune_json": Path(args.tune_json).name, "params": params, "tune_Fmax": tj["tune"]["Fmax"],
           "b": args.b, "datasets": {}}
    checked = []
    with Pool(args.workers) as pool:
        for ds in data.EVAL_DATASETS:
            ids = data.list_ids(ds)[:args.limit]
            scores = pipeline.load_scores(m, ds, P)
            C = np.stack(pool.map(partial(_image, sod_model=m, ds=ds, model=model, params=params, scores=scores),
                                  ids, chunksize=8))                                  # n x curves x 256
            n = len(ids)
            f = dict(zip(CURVES, C.mean(0).max(-1)))
            if args.limit is None:
                if ref is not None:
                    r = ref[ds]
                    assert n == r["n"], (ds, n)
                    for k, rk in (("sod", "sod"), ("vote", "vote"), ("oracle", "oracle_all")):
                        assert abs(f[k] - r[rk]) < 1e-9, (ds, k, f[k], r[rk])
                    checked.append(f"{ds}: sod, vote, oracle = headroom.json[{m}]")
                if deg is not None:
                    assert abs(f["sod"] - deg[ds]["achieved"]) < 1e-9, (ds, f["sod"], deg[ds]["achieved"])
                    checked.append(f"{ds}: sod = degrade.json")
            rng = np.random.default_rng(0)
            idx = rng.integers(0, n, size=(args.b, n))
            fb = np.stack([C[ix].mean(0).max(-1) for ix in idx])                       # b x curves
            g = fb[:, 1] - fb[:, 0]
            rec = {"n": n, "Fmax": {c: float(v) for c, v in f.items()},
                   "gain": float(f["vote"] - f["sod"]), "gain_ci": ci(g),
                   "oracle_gain": float(f["oracle"] - f["sod"]),
                   "share": float((f["vote"] - f["sod"]) / (f["oracle"] - f["sod"])),
                   "oracle_share_of_loss": float((f["oracle"] - f["sod"]) / (1 - f["sod"]))}
            for other in ("samba", "selfreformer"):
                h = head[other][ds]
                rec[other] = {"sod": h["sod"], "gain": h["vote"] - h["sod"], "oracle_gain": h["oracle_all"] - h["sod"],
                              "share": h["vote_share_of_oracle_gain"]}
            out["datasets"][ds] = rec
            print(f"{m} {ds} n={n} " + " ".join(f"{c} {v:.4f}" for c, v in f.items())
                  + f" | gain {rec['gain']:+.4f} [{rec['gain_ci'][0]:+.4f}, {rec['gain_ci'][1]:+.4f}]"
                  f" oracle gain {rec['oracle_gain']:+.4f} share {rec['share']:.1%}"
                  f" | samba {rec['samba']['gain']:+.4f} ({rec['samba']['share']:.1%})"
                  f" selfreformer {rec['selfreformer']['gain']:+.4f} ({rec['selfreformer']['share']:.1%})", flush=True)
    for c in checked:
        print("check ok", c)
    if args.limit is None:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"eval_{m}.json").write_text(json.dumps(out, indent=1))
        print("wrote", OUT / f"eval_{m}.json")
    else:
        print("partial run: nothing written")


if __name__ == "__main__":
    main()
