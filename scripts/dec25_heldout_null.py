"""Dec 25 (review dec25b r5): does the vote's held-out gain for Samba need SAM's masks of the image, or does the tuned
threshold produce it? The null vote of the paper (Table nulls, "SAM, other image"): SAM's three masks and probabilities of
ANOTHER image of the same dataset (make_null_prompts.py --kind perm, a seeded derangement), with the vote tuned on such
null masks of the tuning images by the paper's search (results/tune2/samba_..._null_perm_..._all.json, copied from
code_dec9). Applied unchanged to the held-out sets HRSOD-TE-1k, UHRSD-TE-1k, THUR15K.

Per set: the Samba map, the paper's vote, and the null vote, scored by F^max and at validation thresholds (the Samba
map at 231, its threshold on MSOD + MSRA-B1K; the votes are binary). Reported: vote - sod, null - sod, vote - null with
paired 95% bootstrap intervals (2000 resamples, rng 0). Checks: the Samba map's and the vote's F^max equal
results/dec23_heldout/heldout.json and heldout_thur.json (1e-9).

  python -I scripts/dec24_thur_run.py scripts/dec25_heldout_null.py --workers 30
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

import dec23_heldout_eval as E  # noqa: E402
from sodsam import data, metrics, pipeline  # noqa: E402
from sodsam.fusion2 import fuse2, prepare  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
M = "samba"
SETS = ["HRSOD-TE-1k", "UHRSD-TE-1k", "THUR15K"]
SAMBA_THR = 231


def _image(id_, ds, votes, scores):
    gt = data.load_gt(ds, id_)
    sod = data.read_png(data.run_dir(M, ds, "sod") / f"{id_}.png")
    out = [metrics.f_curve(sod, gt)]
    for p in ("mask_zoom", "null_perm"):
        inp = pipeline.load_inputs(M, ds, p, id_, scores[p])
        assert np.array_equal(inp["sod"], sod)
        out.append(metrics.f_curve(fuse2(prepare(inp), *votes[p][0], votes[p][1]), gt))
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--b", type=int, default=2000)
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    votes = {p: E.load_vote_model(M, p) for p in ("mask_zoom", "null_perm")}
    ref = json.loads((ROOT / "results" / "dec23_heldout" / "heldout.json").read_text())["models"][M]
    ref.update(json.loads((ROOT / "results" / "dec23_heldout" / "heldout_thur.json").read_text())["models"][M])
    res = {"b": args.b, "samba_threshold": SAMBA_THR, "datasets": {}}
    with Pool(args.workers) as pool:
        for ds in SETS:
            ids = data.list_ids(ds)
            scores = {p: pipeline.load_scores(M, ds, p) for p in ("mask_zoom", "null_perm")}
            C = np.stack(pool.map(partial(_image, ds=ds, votes=votes, scores=scores), ids, chunksize=4))   # n x 3 x 256
            n = len(ids)
            Fm = C.mean(0).max(-1)
            assert abs(Fm[0] - ref[ds]["Fmax"]["sod"]) < 1e-9 and abs(Fm[1] - ref[ds]["Fmax"]["vote"]) < 1e-9, (ds, Fm)
            V = np.stack([C[:, 0, 255 - SAMBA_THR], C[:, 1, 127], C[:, 2, 127]], 1)                         # n x 3
            names = ["vote-sod", "null-sod", "vote-null"]
            pairs = [(1, 0), (2, 0), (1, 2)]
            rec = {"n": n, "Fmax": [float(x) for x in Fm], "Fval": [float(x) for x in V.mean(0)]}
            rng = np.random.default_rng(0)
            bf, bv = {k: [] for k in names}, {k: [] for k in names}
            for _ in range(args.b):
                w = np.bincount(rng.integers(0, n, size=n), minlength=n) / n
                mf = np.tensordot(w, C, axes=(0, 0)).max(-1)
                mv = w @ V
                for k, (a, b) in zip(names, pairs):
                    bf[k].append(mf[a] - mf[b])
                    bv[k].append(mv[a] - mv[b])
            for meas, pt, bs in (("fmax", Fm, bf), ("fval", V.mean(0), bv)):
                rec[meas] = {k: {"mean": float(pt[a] - pt[b]), "ci": [float(x) for x in np.percentile(bs[k], [2.5, 97.5])]}
                             for k, (a, b) in zip(names, pairs)}
                print(ds, meas, " | ".join(f"{k} {rec[meas][k]['mean']:+.4f} [{rec[meas][k]['ci'][0]:+.4f}, "
                                           f"{rec[meas][k]['ci'][1]:+.4f}]" for k in names), flush=True)
            res["datasets"][ds] = rec
    od = ROOT / "results" / "dec25_heldout_null"
    od.mkdir(parents=True, exist_ok=True)
    (od / "heldout_null.json").write_text(json.dumps(res, indent=1))
    print("check ok: Samba map and vote F^max = heldout.json; wrote", od / "heldout_null.json")


if __name__ == "__main__":
    main()
