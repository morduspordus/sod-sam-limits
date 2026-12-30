"""Dec 30 (CVIU review dec30a): two earlier comparisons rescored at validation thresholds, the paper's primary scoring.

(1) Refiners from a fair input (r04, r07, r01: CascadePSP and SAMRefiner were given Samba's map binarized at one half,
    which is .006 to .012 below the Samba map, and SAMRefiner ran with SAM ViT-H). Their maps from the Samba mask at
    Samba's validation threshold, 231 of 255, were made on Dec 10 (jobs/dec10, run_refiners_tuned.py):
      cascadepsp_t231      CascadePSP, published weights, README settings
      samrefiner_t231      SAMRefiner, its code with SAM ViT-H
      samrefiner21_t231    SAMRefiner with SAM 2.1 Hiera-L (the paper's SAM) in place of ViT-H
    and, for reference, the Table 1 inputs at one half: cascadepsp, samrefiner.
(2) The encoding of the mask prompt (r01, r02: the paper's prompt feeds 0..255 as logits; twice the logit without the
    box was never tried in the vote): the vote retuned on all 5167 tuning images with the paper's search on SAM's
    masks for 2 L(s) without the box (gc_logit_all, jobs/dec30/logit_tune.sbatch), the box prompt's vote (gc_p2, the
    paper's), and the Dec 3 encoding votes tuned on MSOD + MSRA-B1K only (gc_mask_zoom_{logit,binary,signed,pts}).
Every output is binary (one F at every threshold) except CascadePSP's, which is soft: it is binarized at its own
validation threshold, the curve index that maximizes its mean F over MSOD + MSRA-B1K pooled (CascadePSP run there from
the same input, jobs/dec10/refiners_tuned.sbatch with DSETS="MSOD MSRA-B1K"; the one-half input's validation maps are
cascadepsp_old, which --thr old makes exactly as run_cascadepsp.py). The Samba map is scored at its validation
threshold, as in Table 1 (the paper's vote: gc_zoom). Paired bootstrap over images, 2000 resamples, rng(0) per set,
95% interval and p for each output minus the Samba map and minus the paper's vote.

Checks (asserted): every output but CascadePSP's is binary (one nonzero level); the Samba map's and the paper's vote's mean F equal the
ftune means of rungs_dec27b.json (1e-9); the Samba threshold is 231.

  python scripts/dec30_fair.py --out results/dec30/fair.json [--extra gc_logit_all]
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
from dec26_rungs import pval

ROOT = Path(__file__).resolve().parents[1]
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
M = "samba"
VAL = ["MSOD", "MSRA-B1K"]
SOFT = {"cascadepsp": "cascadepsp_old", "cascadepsp_t231": "cascadepsp_t231"}   # benchmark dir -> validation dir
OUTS = ["cascadepsp", "samrefiner", "cascadepsp_t231", "samrefiner_t231", "samrefiner21_t231",
        "gc_p2", "gc_mask_zoom_logit", "gc_mask_zoom_binary", "gc_mask_zoom_signed", "gc_mask_zoom_pts"]


def _curve(id_, ds, sub):
    gt = data.load_gt(ds, id_)
    p = data.read_png(data.run_dir(M, ds, sub) / f"{id_}.png")
    assert p.shape == gt.shape, (ds, id_, sub, p.shape, gt.shape)
    return metrics.f_curve(p, gt)


def _row(id_, ds, subs, thr, sthr):
    gt = data.load_gt(ds, id_)
    s = data.read_png(data.run_dir(M, ds, "sod") / f"{id_}.png")
    assert s.shape == gt.shape, (ds, id_)
    out = [metrics.f_curve(s, gt)[thr]]
    for sub in subs:
        p = data.read_png(data.run_dir(M, ds, sub) / f"{id_}.png")
        if p.shape != gt.shape:
            raise AssertionError((ds, id_, sub, p.shape, gt.shape))
        c = metrics.f_curve(p, gt)
        if sub in SOFT:
            out.append(c[sthr[sub]])
            continue
        lv = np.unique(p)
        assert len(lv) <= 2 and lv[0] == 0 or len(lv) == 1, (ds, id_, sub, lv[:5])
        assert np.allclose(c[:255], c[0]), (ds, id_, sub)        # binary: the same F at every threshold 1..255
        out.append(c[thr])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--ref", default=str(ROOT / "results" / "dec26_rungs" / "rungs_dec27b.json"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    ref = json.loads(Path(args.ref).read_text())
    assert ref["thresholds"]["sod"] == 231
    thr = 255 - 231
    subs = ["gc_zoom"] + OUTS + args.extra
    res = {"b": args.b, "outputs": subs, "datasets": {}, "checks": []}
    with Pool(args.workers) as pool:
        sthr = {}
        for sub, vsub in SOFT.items():
            cur = []
            for ds in VAL:
                ids = data.list_ids(ds)
                k = len(list(data.run_dir(M, ds, vsub).glob("*.png")))
                assert k >= len(ids), ("incomplete validation maps", ds, vsub, k, len(ids))
                cur.append(np.stack(pool.map(partial(_curve, ds=ds, sub=vsub), ids, chunksize=16)))
            sthr[sub] = int(np.argmax(np.concatenate(cur).mean(0)))
        res["soft_thresholds"] = {sub: 255 - i for sub, i in sthr.items()}
        print("soft validation thresholds (0..255):", res["soft_thresholds"], flush=True)
        for ds in BENCH:
            ids = data.list_ids(ds)
            n = len(ids)
            for sub in subs:
                k = len(list(data.run_dir(M, ds, sub).glob("*.png")))
                assert k >= n, ("incomplete", ds, sub, k, n)
            F = np.array(pool.map(partial(_row, ds=ds, subs=subs, thr=thr, sthr=sthr), ids, chunksize=16))   # n x (1 + len(subs))
            sod, vote = F[:, 0], F[:, 1]
            want = ref["datasets"][ds]["ftune"]["means"]
            assert abs(sod.mean() - want["sod"]) < 1e-9 and abs(vote.mean() - want["vote"]) < 1e-9, (ds, sod.mean(),
                                                                                                    vote.mean())
            res["checks"].append(f"{ds} Samba map and paper vote as rungs_dec27b")
            rng = np.random.default_rng(0)
            W = np.stack([np.bincount(rng.integers(0, n, size=n), minlength=n) / n for _ in range(args.b)])  # b x n
            rec = {"n": n, "sod": float(sod.mean()), "vote": float(vote.mean()), "out": {}}
            for j, sub in enumerate(subs[1:], start=2):
                x = F[:, j]
                e = {"F": float(x.mean())}
                for name, basis in (("-sod", sod), ("-vote", vote)):
                    d = W @ (x - basis)
                    e[name] = {"mean": float((x - basis).mean()), "ci": [float(v) for v in np.percentile(d, [2.5, 97.5])],
                               "p": float(pval(d))}
                rec["out"][sub] = e
                print(f"{ds} {sub:22s} F {x.mean():.4f}  -sod {e['-sod']['mean']:+.4f} "
                      f"[{e['-sod']['ci'][0]:+.4f}, {e['-sod']['ci'][1]:+.4f}]  -vote {e['-vote']['mean']:+.4f} "
                      f"[{e['-vote']['ci'][0]:+.4f}, {e['-vote']['ci'][1]:+.4f}]", flush=True)
            res["datasets"][ds] = rec
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(res, indent=1))
    print(f"FAIR_DONE checks {len(res['checks'])}", flush=True)


if __name__ == "__main__":
    main()
