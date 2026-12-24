"""Dec 24 (review dec24c, major 2): paired intervals on the held-out benchmarks (HRSOD-TE-1k, UHRSD-TE-1k) for Samba,
from the outputs of scripts/dec23_heldout_eval.py (same per-image F curves, recomputed here).

Contrasts (F^max differences): each probe and rung minus the vote (the paper's tuned vote, mask_zoom prompt), and
the DUTS-TR heads minus the head trained on our images (<m>_hz_ho, its first run, the others were not kept).
Paired bootstrap over images, 2000 resamples, rng(0); three-run groups (oof, oofemb, dec, lora) are nested (each
resample draws one run per group, independently) and reported with the mean of the three runs. Check: every F^max
= results/dec23_heldout/heldout.json (1e-9).

  python -I scripts/dec23_heldout_run.py scripts/dec24_heldout_paired.py --workers 30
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

ROOT = Path(__file__).resolve().parents[1]
M = "samba"
GROUPS = ["oof", "oofemb", "dec", "lora"]
CONTRASTS = [("head", "vote"), ("conf", "vote"), ("conf_p2", "vote"), ("vote_p2", "vote")] + \
            [(g, "vote") for g in GROUPS] + [("oof", "head"), ("oofemb", "head")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--b", type=int, default=2000)
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    ref = json.loads((ROOT / "results" / "dec23_heldout" / "heldout.json").read_text())["models"][M]
    runs = E.RUNS[M]
    votes = {suf: E.load_vote_model(M, p) for suf, p in E.PROMPTS.items()}
    res = {"b": args.b, "datasets": {}}
    with Pool(args.workers) as pool:
        for ds in E.HELDOUT:
            ids = data.list_ids(ds)
            scores = {suf: pipeline.load_scores(M, ds, p) for suf, p in E.PROMPTS.items()}
            R = pool.map(partial(E._image, m=M, ds=ds, votes=votes, scores=scores, runs=runs), ids, chunksize=4)
            keys = [k for k in R[0] if not k.startswith("chk_")]
            C = {k: np.stack([r[k] for r in R]) for k in keys}
            F = {k: float(C[k].mean(0).max()) for k in keys}
            for k, v in F.items():
                assert abs(v - ref[ds]["Fmax"][k]) < 1e-9, (ds, k, v, ref[ds]["Fmax"][k])
            n = len(ids)

            def mean_of(name, Fd):
                if name in GROUPS:
                    return float(np.mean([Fd[f"{name}_{j}"] for j in range(3)]))
                return Fd["head_0" if name == "head" else name]

            point = {f"{a}-{b}": mean_of(a, F) - mean_of(b, F) for a, b in CONTRASTS}
            rng = np.random.default_rng(0)
            boot = {k: [] for k in point}
            for _ in range(args.b):
                w = np.bincount(rng.integers(0, n, size=n), minlength=n) / n
                Fb = {k: float((w @ C[k]).max()) for k in keys}
                pick = {g: int(rng.integers(0, 3)) for g in GROUPS}

                def val(name):
                    if name in GROUPS:
                        return Fb[f"{name}_{pick[name]}"]
                    return Fb["head_0" if name == "head" else name]

                for a, b in CONTRASTS:
                    boot[f"{a}-{b}"].append(val(a) - val(b))
            rec = {"n": n}
            for k, v in point.items():
                lo, hi = np.percentile(boot[k], [2.5, 97.5])
                rec[k] = {"mean": v, "ci": [float(lo), float(hi)]}
            res["datasets"][ds] = rec
            print(ds, n, " | ".join(f"{k} {rec[k]['mean']:+.4f} [{rec[k]['ci'][0]:+.4f}, {rec[k]['ci'][1]:+.4f}]"
                                    for k in point), flush=True)
    od = ROOT / "results" / "dec24_heldout_paired"
    od.mkdir(parents=True, exist_ok=True)
    (od / "heldout_paired.json").write_text(json.dumps(res, indent=1))
    print("check ok: all F^max = heldout.json; wrote", od / "heldout_paired.json")


if __name__ == "__main__":
    main()
