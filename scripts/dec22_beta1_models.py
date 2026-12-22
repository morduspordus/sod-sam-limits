"""Dec 22 (CVIU review concern 3): the vote retuned for F with beta^2 = 1 for all seven SOD models of Fig. 2, and the
earlier-vs-recent comparison at beta^2 = 1.

Run with SODSAM_BETA2=1 (asserted). For one SOD model and its beta^2 = 1 vote (tune2 json ..._all_beta1.json, the
paper's search), per benchmark image the F_1 curves (metrics.f_curve) of the SOD map and of the vote (fusion2.fuse2,
paper's prompt mask_zoom). Cached as results/dec22_beta1/curves/curves_<sod>_<ds>.npz; per benchmark F^max of both, the
gain, and its paired bootstrap interval (2000 resamples, rng(0) per benchmark). Writes results/dec22_beta1/<sod>.json.

Checks (asserted): Samba's map and vote reproduce results/dec20_beta1_nulls.json (Fmax sod, sam) to 1e-9; SelfReformer's
reproduce Table S4 (tables/suppl_beta1.tex: .893 .934 .808 .871 .924 and .917 .951 .829 .889 .939) to rounding.

  SODSAM_BETA2=1 python -I scripts/dec22_beta1_models.py --sod-model mdsam --tune-json <json> --workers 30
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
OUT = ROOT / "results" / "dec22_beta1"
PROMPT = "mask_zoom"
S4 = {"selfreformer": {"sod": [.893, .934, .808, .871, .924], "vote": [.917, .951, .829, .889, .939]}}


def _image(id_, sod_model, ds, model, params, scores):
    inp = pipeline.load_inputs(sod_model, ds, PROMPT, id_, scores)
    gt = inp["gt"].astype(bool)
    v = fuse2(prepare(inp), *model, params)
    assert set(np.unique(v)) <= {0, 255}, (ds, id_)
    return np.stack([metrics.f_curve(inp["sod"], gt), metrics.f_curve(v, gt)]).astype(np.float64)


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", required=True)
    ap.add_argument("--tune-json", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--b", type=int, default=2000)
    args = ap.parse_args()
    assert metrics.BETA2 == 1.0, "run with SODSAM_BETA2=1"
    m = args.sod_model
    tj = json.loads(Path(args.tune_json).read_text())
    a = tj["args"]
    assert str(args.tune_json).endswith("_beta1.json") and tj["prompt"] == PROMPT and a["sod_model"] == m, args.tune_json
    assert a["tune_half"] == "all" and a["datasets"] == data.TUNE_DATASETS_ALL and a.get("limit") is None, a
    assert (a["n_random"], a["rounds"], a["n_refine"], a["seed"]) == (300, 2, 80, 0), a
    assert (a["unary"], a["pairwise"], a["output"]) == ("linear", "paper", "binary"), a
    model, params = tuple(tj["model"]), tj["params"]
    ref = json.loads((ROOT / "results" / "dec20_beta1_nulls.json").read_text()) if m == "samba" else None
    (OUT / "curves").mkdir(parents=True, exist_ok=True)
    out = {"sod_model": m, "beta2": metrics.BETA2, "tune_json": Path(args.tune_json).name, "datasets": {}}
    with Pool(args.workers) as pool:
        for j, ds in enumerate(data.EVAL_DATASETS):
            ids = data.list_ids(ds)
            scores = pipeline.load_scores(m, ds, PROMPT)
            C = np.stack(pool.map(partial(_image, sod_model=m, ds=ds, model=model, params=params, scores=scores),
                                  ids, chunksize=8))
            f = C.mean(0).max(-1)
            if ref is not None:
                r = ref["datasets"][ds]["Fmax"]
                assert abs(f[0] - r["sod"]) < 1e-9 and abs(f[1] - r["sam"]) < 1e-9, (ds, f, r["sod"], r["sam"])
            if m in S4:
                assert abs(f[0] - S4[m]["sod"][j]) <= 0.0005 + 1e-9 and abs(f[1] - S4[m]["vote"][j]) <= 0.0005 + 1e-9, \
                    (ds, f, S4[m]["sod"][j], S4[m]["vote"][j])
            np.savez_compressed(OUT / "curves" / f"curves_{m}_{ds}.npz", sod=C[:, 0].astype(np.float32),
                                vote=C[:, 1].astype(np.float32))
            rng = np.random.default_rng(0)
            idx = rng.integers(0, len(ids), size=(args.b, len(ids)))
            g = np.array([C[ix].mean(0).max(-1) @ np.array([-1.0, 1.0]) for ix in idx])
            out["datasets"][ds] = {"n": len(ids), "sod": float(f[0]), "vote": float(f[1]), "gain": float(f[1] - f[0]),
                                   "gain_ci": ci(g)}
            print(f"{m} {ds} F1max sod {f[0]:.4f} vote {f[1]:.4f} gain {f[1] - f[0]:+.4f} "
                  f"[{ci(g)[0]:+.4f}, {ci(g)[1]:+.4f}]", flush=True)
    if ref is not None or m in S4:
        print("check ok:", "dec20_beta1_nulls.json" if ref is not None else "Table S4")
    (OUT / f"{m}.json").write_text(json.dumps(out, indent=1))
    print("wrote", OUT / f"{m}.json")


if __name__ == "__main__":
    main()
