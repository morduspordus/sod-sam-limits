"""Dec 24 (review dec24e M3): one confirmatory family on the held-out benchmarks, every rung of Table 5 (configs)
against the paper's tuned vote for Samba, with Holm's correction over the whole family.

Rungs (F^max differences to the vote, mask_zoom prompt): the head trained on our images (first run, the others were not
kept), SAM's most confident mask with the box prompt (conf_p2), the DUTS-TR out-of-fold heads without and with SAM's
image embedding, the DUTS-TR head with the SAM-free colour-region stand-ins (colreg, scripts/dec24_colreg.py), and the
DUTS-TR adapted SAMs (decoder, decoder with LoRA). Three-run groups are nested (each resample draws one run per group).
Also, outside the family, colreg against the two SAM heads (oof - colreg, oofemb - colreg): does the DUTS-TR head
need SAM's masks, or do any image-specific regions do?

Paired bootstrap over images, 2000 resamples, rng(0) per dataset, as scripts/dec24_heldout_paired.py; two-sided p =
min(1, 2 min(#{d <= 0}, #{d >= 0}) + 1) / (B + 1)); Holm over the family (rungs x datasets) at .05.
Checks: on the datasets of results/dec23_heldout/heldout.json every stored F^max is reproduced (1e-9).
Dec 25 (reviews dec25): --measure f05 scores every map by the mean per-image F at the fixed threshold 128/255 of the
min-max normalized map (scripts/fixed_f.py's F05), so no soft map picks its threshold on the test images; the family
and its Holm correction are unchanged, and each family rung against the Samba map is added outside the family.
--measure ftune instead takes each soft map's threshold from the validation images MSOD + MSRA-B1K (tune_thresholds).
Output heldout_holm.json (fmax), heldout_holm_f05.json, or heldout_holm_ftune.json.

  python -I scripts/dec24_heldout_holm.py --datasets HRSOD-TE-1k UHRSD-TE-1k THUR15K --workers 30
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
import boot_weights  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
M = "samba"
GROUPS = ["oof", "oofemb", "colreg", "dec", "lora"]
FAMILY = ["head", "conf_p2", "oof", "oofemb", "colreg", "dec", "lora"]
EXTRA = [("oof", "colreg"), ("oofemb", "colreg")]


def register(names):
    for n in names:
        if n not in data.DATASETS:
            data.DATASETS[n] = (f"{n}/images", f"{n}/masks")


TUNE_SETS = ["MSOD", "MSRA-B1K"]


def _tune_curve(id_, run, ds):
    return metrics.f_curve(data.read_png(data.run_dir(run, ds, "sod") / f"{id_}.png"), data.load_gt(ds, id_))


def tune_thresholds(pool, runs):
    """Dec 25: each soft map's threshold, the f_curve index that maximizes the mean F over the pooled validation images
    MSOD + MSRA-B1K (the head's epoch-selection images, never a benchmark): the Samba map, our head (samba_hz_tune),
    and every run of the DUTS-TR heads and adapted SAMs (maps written by jobs/dec25_tune/maps.sbatch)."""
    tags = {"sod": M, "head_0": "samba_hz_tune"}
    for g, rs in runs.items():
        if g == "head":
            continue
        for j, r in enumerate(rs):
            tags[f"{g}_{j}"] = r[:-3] + "_tune" if r.endswith("_ho") else r
    thr = {}
    for k, t in tags.items():
        curves = []
        for ds in TUNE_SETS:
            ids = data.list_ids(ds)
            d = data.run_dir(t, ds, "sod")
            assert all((d / f"{i}.png").exists() for i in ids), ("missing tuning maps", t, ds)
            curves += pool.map(partial(_tune_curve, run=t, ds=ds), ids, chunksize=16)
        thr[k] = int(np.argmax(np.mean(curves, axis=0)))
    return thr


def holm(ps):
    order = np.argsort(ps)
    m, adj, run = len(ps), np.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--measure", choices=["fmax", "f05", "ftune"], default="fmax")
    ap.add_argument("--boot", choices=boot_weights.MODES, default="iid",
                    help="Dec 30: image resampling on THUR15K (scripts/boot_weights.py), iid as before, strata within its "
                         "five categories, or cluster over them (other sets stay iid, same draws); non-iid adds per-category "
                         "differences and the suffix _<boot> to the output name")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "dec24_heldout_holm"))
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    register(args.datasets)
    ref = json.loads((ROOT / "results" / "dec23_heldout" / "heldout.json").read_text())["models"][M]
    runs = dict(E.RUNS[M])
    runs["colreg"] = [f"samba_hz_oof_colreg_s{s}_ho" for s in range(3)]
    votes = {suf: E.load_vote_model(M, p) for suf, p in E.PROMPTS.items()}
    res = {"b": args.b, "measure": args.measure, "family": FAMILY, "datasets": {}}
    if args.boot != "iid":
        res["boot"] = args.boot
    tests = []
    with Pool(args.workers) as pool:
        thr = tune_thresholds(pool, runs) if args.measure == "ftune" else None
        if thr is not None:
            res["thresholds"] = {k: 255 - i for k, i in thr.items()}
            print("tuned thresholds (0..255):", json.dumps(res["thresholds"]), flush=True)
        for ds in args.datasets:
            ids = data.list_ids(ds)
            scores = {suf: pipeline.load_scores(M, ds, p) for suf, p in E.PROMPTS.items()}
            R = pool.map(partial(E._image, m=M, ds=ds, votes=votes, scores=scores, runs=runs), ids, chunksize=4)
            keys = [k for k in R[0] if not k.startswith("chk_")]
            C = {k: np.stack([r[k] for r in R]) for k in keys}
            if args.measure == "f05":
                C = {k: v[:, 255 - 128] for k, v in C.items()}          # per-image F at the threshold 128
                F = {k: float(C[k].mean()) for k in keys}
            elif args.measure == "ftune":                                # per-image F at each map's tuned threshold
                C = {k: v[:, thr.get(k, 255 - 128)] for k, v in C.items()}   # binary maps: any threshold in (0, 255]
                F = {k: float(C[k].mean()) for k in keys}
            else:
                F = {k: float(C[k].mean(0).max()) for k in keys}
            if ds in ref and args.measure == "fmax":
                for k, v in ref[ds]["Fmax"].items():
                    assert abs(F[k] - v) < 1e-9, (ds, k, F[k], v)
            n = len(ids)

            def mean_of(name, Fd):
                if name in GROUPS:
                    return float(np.mean([Fd[f"{name}_{j}"] for j in range(3)]))
                return Fd["head_0" if name == "head" else name]

            pairs = [(a, "vote") for a in FAMILY] + EXTRA + ([(a, "sod") for a in FAMILY + ["vote"]] if args.measure != "fmax" else [])
            point = {f"{a}-{b}": mean_of(a, F) - mean_of(b, F) for a, b in pairs}
            rng = np.random.default_rng(0)
            draw = boot_weights.sampler(ids, args.boot, ds)
            if args.boot != "iid" and ds == "THUR15K":
                assert len(boot_weights.categories(ids)[0]) == 5, boot_weights.categories(ids)[0]
            boot = {k: [] for k in point}
            for _ in range(args.b):
                w = draw(rng)
                Fb = {k: float(w @ C[k]) if args.measure != "fmax" else float((w @ C[k]).max()) for k in keys}
                pick = {g: int(rng.integers(0, 3)) for g in GROUPS}

                def val(name):
                    if name in GROUPS:
                        return Fb[f"{name}_{pick[name]}"]
                    return Fb["head_0" if name == "head" else name]

                for a, b in pairs:
                    boot[f"{a}-{b}"].append(val(a) - val(b))
            rec = {"n": n, "Fmax": {"sod": F["sod"], "vote": F["vote"],
                                    **{g: mean_of(g, F) for g in FAMILY}}}
            for k, v in point.items():
                d = np.array(boot[k])
                p = min(1.0, (2 * min((d <= 0).sum(), (d >= 0).sum()) + 1) / (args.b + 1))
                lo, hi = np.percentile(d, [2.5, 97.5])
                rec[k] = {"mean": v, "ci": [float(lo), float(hi)], "p": float(p)}
                if k.split("-")[0] in FAMILY and k.endswith("-vote"):
                    tests.append((ds, k, p))
            if args.boot != "iid" and ds == "THUR15K":                    # point differences within each category
                rec["by_category"] = {}
                for c, idx in zip(*boot_weights.categories(ids)):
                    Fc = {k: float(C[k][idx].mean()) if args.measure != "fmax" else float(C[k][idx].mean(0).max())
                          for k in keys}
                    rec["by_category"][c] = {"n": int(len(idx)),
                                             **{f"{a}-{b}": mean_of(a, Fc) - mean_of(b, Fc) for a, b in pairs}}
                    print(f"  {c} n {len(idx)}", " ".join(f"{a}-{b} {rec['by_category'][c][f'{a}-{b}']:+.4f}"
                                                        for a, b in pairs), flush=True)
            res["datasets"][ds] = rec
            print(ds, n, " | ".join(f"{k} {rec[k]['mean']:+.4f} [{rec[k]['ci'][0]:+.4f}, {rec[k]['ci'][1]:+.4f}] "
                                    f"p={rec[k]['p']:.4f}" for k in point), flush=True)
    adj = holm(np.array([t[2] for t in tests]))
    for (ds, k, _), a in zip(tests, adj):
        res["datasets"][ds][k]["p_holm"] = float(a)
        res["datasets"][ds][k]["holm_sig"] = bool(a < .05)
    res["n_tests"] = len(tests)
    for ds in args.datasets:
        print(ds, " ".join(f"{k}:{'*' if res['datasets'][ds][k]['holm_sig'] else '-'}({res['datasets'][ds][k]['p_holm']:.4f})"
                           for k in res["datasets"][ds] if isinstance(res["datasets"][ds][k], dict) and "p_holm" in res["datasets"][ds][k]))
    od = Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    name = "heldout_holm.json" if args.measure == "fmax" else f"heldout_holm_{args.measure}.json"
    if args.b != 2000:
        name = name.replace(".json", f"_b{args.b}.json")
    if args.boot != "iid":
        name = name.replace(".json", f"_{args.boot}.json")
    (od / name).write_text(json.dumps(res, indent=1))
    print("wrote", od / name, "tests", len(tests))


if __name__ == "__main__":
    main()
