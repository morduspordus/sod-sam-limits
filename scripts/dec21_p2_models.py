"""Dec 21 CVIU review (major 1): the vote and the per-image oracle with the box prompt (P2, mask_zoom_logit_box) for
all seven SOD models of Fig. 2 / Table 2, which the paper gives only for the paper's prompt.

For one SOD model with stored P2 masks (output/<sod>/<ds>/sam_mask_zoom_logit_box) and its vote retuned on them (tune2
json, the paper's search), per benchmark image the F curves (metrics.f_curve) of
  sod        the SOD map
  vote_p2    the vote retuned on the P2 masks (fusion2.fuse2)
  conf_p2    SAM's most confident P2 mask
  oracle_p2  per image, with the ground truth, the best of the SOD map and the three P2 masks (ties to the SOD map),
             exactly as scripts/dec20_p2_oracle.py and dec18_headroom.py (oracle_all)
The curves are cached (results/dec21_p2/curves/curves_<sod>_<ds>.npz, float32) for scripts/dec21_p2_share_boot.py.
Per benchmark: F^max of each, the vote's gain, its share of the oracle's gain, the same two for the paper's prompt (read
from results/dec18_headroom/headroom.json), and a paired bootstrap (2000 resamples, rng(0) per benchmark) of
vote_p2 - sod.

Checks (asserted, 1e-9, on the float64 curves):
  sod reproduces results/dec18_headroom/headroom.json for every model;
  for the models of scripts/dec20_p2_oracle.py (results/dec20_p2/<sod>.json exists: samba, selfreformer), vote_p2,
  conf_p2 and oracle_p2 reproduce that file.

  python -I scripts/dec21_p2_models.py --sod-model mdsam --tune-json <P2 tune2 json> --workers 8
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
OUT = ROOT / "results" / "dec21_p2"
P2 = "mask_zoom_logit_box"
CURVES = ("sod", "vote_p2", "conf_p2", "oracle_p2")


def _best(cs):
    return cs[int(np.argmax([c.max() for c in cs]))]          # ties go to the first (the SOD map)


def _image(id_, sod_model, ds, model, params, scores):
    gt = data.load_gt(ds, id_)
    sod = data.read_png(data.run_dir(sod_model, ds, "sod") / f"{id_}.png")
    c_sod = metrics.f_curve(sod, gt)
    d = data.run_dir(sod_model, ds, f"sam_{P2}")
    masks = [(data.read_png(d / f"{id_}_{k}.png") > 0).astype(np.uint8) * 255 for k in (1, 2, 3)]
    c_p2 = [metrics.f_curve(m, gt) for m in masks]
    inp = pipeline.load_inputs(sod_model, ds, P2, id_, scores)
    assert np.array_equal(inp["sod"], sod)
    for k in range(3):                                         # the vote sees the same three masks as the oracle
        assert np.array_equal(inp["sam"][k].astype(bool), masks[k] > 0), (ds, id_, k)
    vote_p2 = fuse2(prepare(inp), *model, params)
    assert set(np.unique(vote_p2)) <= {0, 255}, (ds, id_)
    conf_p2 = inp["sam"][int(np.argmax(inp["scores"]))].astype(np.uint8) * 255
    return np.stack([c_sod, metrics.f_curve(vote_p2, gt), metrics.f_curve(conf_p2, gt),
                     _best([c_sod] + c_p2)]).astype(np.float64)


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", required=True)
    ap.add_argument("--tune-json", required=True, help="tune2 json of the vote retuned on the P2 masks of this model")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--datasets", nargs="+", default=None, help="subset of the benchmarks (local test, nothing written)")
    ap.add_argument("--limit", type=int, default=None, help="first N ids per benchmark (smoke test, no checks)")
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3, "beta^2 must be 0.3 (unset SODSAM_BETA2)"
    m = args.sod_model
    tj = json.loads(Path(args.tune_json).read_text())
    a = tj["args"]
    assert tj["prompt"] == P2 and a["sod_model"] == m and tj["tune"]["n"] == 5167, "not the P2 vote of this model"
    assert a["tune_half"] == "all" and a["datasets"] == data.TUNE_DATASETS_ALL and a.get("limit") is None, a
    assert (a["n_random"], a["rounds"], a["n_refine"], a["seed"]) == (300, 2, 80, 0), a
    assert (a["unary"], a["pairwise"], a["output"]) == ("linear", "paper", "binary"), a
    assert not tj.get("band") and tj.get("objective", "fmax") == "fmax" and not str(args.tune_json).endswith("_beta1.json")
    model, params = tuple(tj["model"]), tj["params"]
    ref_head = json.loads((ROOT / "results" / "dec18_headroom" / "headroom.json").read_text())[m]
    p20 = ROOT / "results" / "dec20_p2" / f"{m}.json"
    ref20 = json.loads(p20.read_text()) if p20.exists() else None
    if ref20 is not None:
        assert ref20["params_p2"] == params, "results/dec20_p2/<sod>.json used other P2 parameters"
    full = args.limit is None and args.datasets is None
    out = {"sod_model": m, "tune_json": Path(args.tune_json).name, "params_p2": params, "tune_Fmax": tj["tune"]["Fmax"],
           "b": args.b, "datasets": {}}
    (OUT / "curves").mkdir(parents=True, exist_ok=True)
    checked = []
    with Pool(args.workers) as pool:
        for ds in (args.datasets or data.EVAL_DATASETS):
            assert ds in data.EVAL_DATASETS, ds
            ids = data.list_ids(ds)[:args.limit]
            scores = pipeline.load_scores(m, ds, P2)
            C = np.stack(pool.map(partial(_image, sod_model=m, ds=ds, model=model, params=params, scores=scores),
                                  ids, chunksize=8))                                  # n x curves x 256
            n = len(ids)
            f = dict(zip(CURVES, C.mean(0).max(-1)))
            if args.limit is None:
                assert n == ref_head[ds]["n"], (ds, n)
                assert abs(f["sod"] - ref_head[ds]["sod"]) < 1e-9, (ds, f["sod"], ref_head[ds]["sod"])
                msg = f"{ds}: sod = headroom.json"
                if ref20 is not None:
                    r = ref20["datasets"][ds]["Fmax"]
                    for k in ("vote_p2", "conf_p2", "oracle_p2"):
                        assert abs(f[k] - r[k]) < 1e-9, (ds, k, f[k], r[k])
                    msg += f", vote_p2/conf_p2/oracle_p2 = dec20_p2/{m}.json"
                checked.append(msg)
            if full:
                np.savez_compressed(OUT / "curves" / f"curves_{m}_{ds}.npz",
                                    **{k: C[:, j].astype(np.float32) for j, k in enumerate(CURVES)})
            rng = np.random.default_rng(0)
            idx = rng.integers(0, n, size=(args.b, n))
            fb = np.stack([C[ix].mean(0).max(-1) for ix in idx])                       # b x curves
            g = fb[:, 1] - fb[:, 0]
            h = ref_head[ds]
            rec = {"n": n, "Fmax": {c: float(v) for c, v in f.items()},
                   "p2": {"gain": float(f["vote_p2"] - f["sod"]), "gain_ci": ci(g),
                          "oracle_gain": float(f["oracle_p2"] - f["sod"]),
                          "share": float((f["vote_p2"] - f["sod"]) / (f["oracle_p2"] - f["sod"])),
                          "oracle_share_of_loss": float((f["oracle_p2"] - f["sod"]) / (1 - f["sod"]))},
                   "paper": {"gain": h["vote"] - h["sod"], "oracle_gain": h["oracle_all"] - h["sod"],
                             "share": h["vote_share_of_oracle_gain"], "oracle_share_of_loss": h["oracle_share_of_loss"]}}
            out["datasets"][ds] = rec
            print(f"{m} {ds} n={n} " + " ".join(f"{c} {v:.4f}" for c, v in f.items()), flush=True)
            for k in ("paper", "p2"):
                r = rec[k]
                print(f"   {k:5s} vote gain {r['gain']:+.4f}  oracle gain {r['oracle_gain']:+.4f}  share {r['share']:.1%}  "
                      f"oracle share of loss {r['oracle_share_of_loss']:.1%}", flush=True)
            print(f"   p2 gain ci [{rec['p2']['gain_ci'][0]:+.4f}, {rec['p2']['gain_ci'][1]:+.4f}]", flush=True)
    for c in checked:
        print("check ok", c)
    if full:
        (OUT / f"models_{m}.json").write_text(json.dumps(out, indent=1))
        print("wrote", OUT / f"models_{m}.json")
    else:
        print("partial run: nothing written")


if __name__ == "__main__":
    main()
