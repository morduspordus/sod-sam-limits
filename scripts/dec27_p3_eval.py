"""Dec 27 (reviews dec26c item 2): SAM's own mask with the box prompt plus uncertainty-driven points (P3,
sam_mask_zoom_logit_box_unc, sam_prompting.sod_points_unc), for Samba on the five benchmarks, against the Samba map and
against SAM's mask with the box prompt alone (sam_mask_zoom_logit_box).

Rows: sod (Samba's soft map; F^max, and F at its validation threshold, the curve index stored in
results/dec26_measures/measures.json, thresholds sod_0), sam_p2 and sam_p3 (SAM's most confident mask, binary, the same F
at any threshold). Per image the F curve (beta^2 = 0.3, metrics.f_curve) and MAE. Paired 95% bootstrap over images, 2000
resamples with the generator of dec26_measures (rng 0), so the sam_p2 - sod differences reproduce that json.

Checks (asserted): sod F^max and Ftune and sam_p2 F^max equal measures.json (1e-9), and the bootstrap of sam_p2 - sod
under F^max and Ftune equals its stored interval (1e-9).

  python scripts/dec27_p3_eval.py --measures results/dec26_measures/measures.json --workers 8 [--limit 40]
"""
import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from sodsam import data, metrics
from dec26_measures import boot, boot_fmax

BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
SM = "samba"
TAGS = {"sam_p2": "sam_mask_zoom_logit_box", "sam_p3": "sam_mask_zoom_logit_box_unc"}
B = 2000


def _image(id_, ds, scores):
    gt = data.load_gt(ds, id_)
    out = {}
    sod = data.read_png(data.run_dir(SM, ds, "sod") / f"{id_}.png")
    preds = {"sod": sod}
    for row, tag in TAGS.items():
        k = int(np.argmax(scores[tag][id_])) + 1
        preds[row] = (data.read_png(data.run_dir(SM, ds, tag) / f"{id_}_{k}.png") > 0).astype(np.uint8) * 255
    for row, p in preds.items():
        assert p.shape == gt.shape, (ds, id_, row, p.shape, gt.shape)
        out[row] = (metrics.f_curve(p, gt), float(metrics.mae(p, gt)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measures", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="results/dec27_p3/p3_eval.json")
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    M = json.loads(Path(args.measures).read_text())["models"][SM]
    thr = M["thresholds"]["sod_0"][0]
    res = {"threshold": thr, "datasets": {}}
    with Pool(args.workers) as pool:
        for ds in BENCH:
            ids = data.list_ids(ds)[:args.limit]
            scores = {t: json.loads((data.run_dir(SM, ds, t) / "scores.json").read_text()) for t in TAGS.values()}
            recs = pool.map(partial(_image, ds=ds, scores=scores), ids, chunksize=8)
            n = len(recs)
            idx = np.random.default_rng(0).integers(0, n, (B, n))
            cur = {r: np.stack([x[r][0] for x in recs]) for r in recs[0]}
            mae = {r: np.array([x[r][1] for x in recs]) for r in recs[0]}
            ft = {r: (c[:, thr] if r == "sod" else c[:, 128]) for r, c in cur.items()}
            rows = {r: {"Fmax": float(c.mean(0).max()), "Ftune": float(ft[r].mean()), "MAE": float(mae[r].mean())}
                    for r, c in cur.items()}
            diff = {}
            for a, b in (("sam_p3", "sod"), ("sam_p2", "sod"), ("sam_p3", "sam_p2")):
                diff[f"{a}-{b}"] = {"Fmax": boot_fmax(cur[a], cur[b], idx), "Ftune": boot(ft[a], ft[b], idx),
                                    "MAE": boot(mae[a], mae[b], idx)}
            d = {"n": n, "rows": rows, "diff": diff}
            if args.limit is None:
                st = M["datasets"][ds]
                for r, m in (("sod", "Fmax"), ("sod", "Ftune"), ("sam_p2", "Fmax")):
                    assert abs(rows[r][m] - st["rows"][r][m]) < 1e-9, (ds, r, m, rows[r][m], st["rows"][r][m])
                for m in ("Fmax", "Ftune"):
                    got, want = diff["sam_p2-sod"][m], st["diff"]["sam_p2-sod"][m]
                    assert max(abs(x - y) for x, y in zip(got, want)) < 1e-9, (ds, m, got, want)
                d["checked"] = True
            res["datasets"][ds] = d
            print(ds, n, {r: {m: round(v, 4) for m, v in x.items()} for r, x in rows.items()},
                  {k: [round(v, 4) for v in x["Ftune"]] for k, x in diff.items()}, "checked", d.get("checked"),
                  flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print("P3_EVAL_DONE", out)


if __name__ == "__main__":
    main()
