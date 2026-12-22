"""Dec 21 CVIU review (item 26, question 2): F^max of each SOD map and of SAM's most confident mask (paper's zoom-in
prompt) on the vote's tuning images (MSOD, MSRA-B1K, MSRA-B4K, and pooled over all 5167), for one SOD model.

Per image the F curve (metrics.f_curve) of the SOD map and of SAM's most confident mask (pipeline.run_method
"sam_conf": the mask with the highest SAM score), F^max of the mean curve per dataset and pooled. Writes
results/dec21_tunef/<sod>.json.

Check (asserted, 1e-9, on ECSSD, run with --check): the same code reproduces the SOD map's F^max of
results/dec18_headroom/headroom.json and, when --ref-eval is given (a fuse_eval json of this model with the zoom-in
prompt), its sam_conf F^max.

  python -I scripts/dec21_tune_f.py --sod-model u2net --check --ref-eval results/eval_u2net_zoom.json --workers 8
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

ROOT = Path(__file__).resolve().parents[1]
PROMPT = "mask_zoom"


def _image(id_, sod_model, ds, scores):
    inp = pipeline.load_inputs(sod_model, ds, PROMPT, id_, scores)
    gt = inp["gt"].astype(bool)
    conf = inp["sam"][int(np.argmax(inp["scores"]))].astype(np.uint8) * 255
    return np.stack([metrics.f_curve(inp["sod"], gt), metrics.f_curve(conf, gt)]).astype(np.float64)


def curves(pool, m, ds):
    scores = pipeline.load_scores(m, ds, PROMPT)
    return np.stack(pool.map(partial(_image, sod_model=m, ds=ds, scores=scores), data.list_ids(ds), chunksize=16))


def fmax(C):
    return {"sod": float(C[:, 0].mean(0).max()), "sam_conf": float(C[:, 1].mean(0).max()), "n": int(len(C))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--ref-eval", default=None)
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    m = args.sod_model
    with Pool(args.workers) as pool:
        if args.check:
            f = fmax(curves(pool, m, "ECSSD"))
            ref = json.loads((ROOT / "results" / "dec18_headroom" / "headroom.json").read_text())[m]["ECSSD"]["sod"]
            assert abs(f["sod"] - ref) < 1e-9, (f["sod"], ref)
            msg = f"check ok: ECSSD sod {f['sod']:.6f} = headroom.json"
            if args.ref_eval:
                r = json.loads(Path(args.ref_eval).read_text())["datasets"]["ECSSD"]
                assert abs(f["sod"] - r["sod"]["Fmax"]) < 1e-9 and abs(f["sam_conf"] - r["sam_conf"]["Fmax"]) < 1e-9, \
                    (f, r["sod"]["Fmax"], r["sam_conf"]["Fmax"])
                msg += f", sam_conf {f['sam_conf']:.6f} = {Path(args.ref_eval).name}"
            print(msg, flush=True)
        out = {"sod_model": m, "prompt": PROMPT, "datasets": {}}
        allc = []
        for ds in data.TUNE_DATASETS_ALL:
            C = curves(pool, m, ds)
            allc.append(C)
            out["datasets"][ds] = fmax(C)
            print(m, ds, out["datasets"][ds], flush=True)
        out["pooled"] = fmax(np.concatenate(allc))
        assert out["pooled"]["n"] == 5167, out["pooled"]["n"]
        print(m, "pooled", out["pooled"], flush=True)
    od = ROOT / "results" / "dec21_tunef"
    od.mkdir(parents=True, exist_ok=True)
    (od / f"{m}.json").write_text(json.dumps(out, indent=1))
    print("wrote", od / f"{m}.json")


if __name__ == "__main__":
    main()
