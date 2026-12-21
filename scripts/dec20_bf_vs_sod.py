"""Dec 20 review question 2, follow-up: is the outline of the vote tuned for BF (tune2.py --objective bf) better than the SOD
map's, measured as Table 5 measures the SOD map (binarized at the threshold chosen per measure on the tuning images)?

Per benchmark image with a non-empty ground truth: trimap IoU (5 px) and BF (3 px) of the BF-tuned vote (fusion2.fuse2,
binary) and of the SOD map at its tuned thresholds, read from the paper's review2 records (results/review2/<sod>_<ds>.pkl,
thresholds of results/review2/report_<sod>.json "thr_tuned"). Paired bootstrap over these images (2000 resamples, rng(0)).
Checks (asserted, 1e-9): the SOD map's means are those of report_<sod>.json (Table 5 "SOD map, tuned thr."), and the
vote's means are those of the cluster evaluation results/dec20_vote_variants/<sod>.json ("bf").

  python -I scripts/dec20_bf_vs_sod.py --workers 12
"""
import argparse
import json
import pickle
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from review2 import bscores
from review_eval import contour, dist_to
from sodsam import data, pipeline
from sodsam.fusion2 import fuse2, prepare

ROOT = Path(__file__).resolve().parents[1]


def _vote(id_, ds, sod_model, model, params, scores):
    inp = pipeline.load_inputs(sod_model, ds, "mask_zoom", id_, scores)
    G = inp["gt"].astype(bool)
    if not G.any():
        return id_, None
    b = bscores(fuse2(prepare(inp), *model, params) > 0, G, dist_to(contour(G)))
    return id_, (b["tiou5"], b["bf"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--b", type=int, default=2000)
    args = ap.parse_args()
    out = {}
    for m in ("samba", "selfreformer"):
        J = json.loads((ROOT / "results" / "tune2" /
                        f"{m}_MSOD+MSRA-B1K+MSRA-B4K_mask_zoom_linear_paper_binary_all_objbf.json").read_text())
        assert J["objective"] == "bf" and not J["band"]
        rep = json.loads((ROOT / "results" / "review2" / f"report_{m}.json").read_text())
        thr = rep["thr_tuned"]["sod"]
        ev = json.loads((ROOT / "results" / "dec20_vote_variants" / f"{m}.json").read_text())
        rng = np.random.default_rng(0)
        with Pool(args.workers) as pool:
            for ds in data.EVAL_DATASETS:
                recs = [r for r in pickle.load(open(ROOT / "results" / "review2" / f"{m}_{ds}.pkl", "rb"))["records"]
                        if not r["gt_empty"]]
                sod = np.array([[r["bnd"]["sod"][thr["tiou5"]]["tiou5"], r["bnd"]["sod"][thr["bf"]]["bf"]] for r in recs])
                ref = rep[ds]["boundary"]["sod"]
                assert abs(sod[:, 0].mean() - ref["tiou5"]["tuned"]) < 1e-9 and abs(sod[:, 1].mean() - ref["bf"]["tuned"]) < 1e-9, ds
                scores = pipeline.load_scores(m, ds, "mask_zoom")
                got = dict(pool.map(partial(_vote, ds=ds, sod_model=m, model=tuple(J["model"]), params=J["params"],
                                            scores=scores), [r["id"] for r in recs], chunksize=8))
                vote = np.array([got[r["id"]] for r in recs])
                assert abs(vote[:, 1].mean() - ev["datasets"][ds]["bf"]["bf"]) < 1e-9, (ds, vote[:, 1].mean())
                assert abs(vote[:, 0].mean() - ev["datasets"][ds]["tiou5"]["bf"]) < 1e-9, ds
                d = vote - sod
                idx = rng.integers(0, len(d), size=(args.b, len(d)))
                bm = np.stack([d[ix].mean(0) for ix in idx])
                rec = {"n": len(d), "sod": sod.mean(0).tolist(), "vote_bf": vote.mean(0).tolist(), "diff": d.mean(0).tolist(),
                       "ci_tiou5": np.percentile(bm[:, 0], [2.5, 97.5]).tolist(), "ci_bf": np.percentile(bm[:, 1], [2.5, 97.5]).tolist()}
                out.setdefault(m, {})[ds] = rec
                print(f"{m:12s} {ds:9s} tIoU SOD {rec['sod'][0]:.3f} vote_bf {rec['vote_bf'][0]:.3f} diff {rec['diff'][0]:+.4f} "
                      f"[{rec['ci_tiou5'][0]:+.4f}, {rec['ci_tiou5'][1]:+.4f}] | BF SOD {rec['sod'][1]:.3f} vote_bf {rec['vote_bf'][1]:.3f} "
                      f"diff {rec['diff'][1]:+.4f} [{rec['ci_bf'][0]:+.4f}, {rec['ci_bf'][1]:+.4f}]", flush=True)
    p = ROOT / "results" / "dec20_vote_variants" / "bf_vs_sod.json"
    p.write_text(json.dumps(out, indent=1))
    print("checks passed (report_<sod>.json, dec20_vote_variants/<sod>.json); wrote", p)


if __name__ == "__main__":
    main()
