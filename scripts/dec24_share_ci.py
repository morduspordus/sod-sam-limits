"""Dec 24 (reviews dec24f): intervals for the shares that the paper gives without them, and PASCAL-S without its
images with an empty ground truth.

A. Table headroom: per SOD model (7) and benchmark, the vote's share of the per-image oracle's gain,
   (vote - SOD) / (oracle - SOD), and the oracle's gain as a share of the loss 1 - F^max, with percentile 95%
   intervals from a bootstrap over images (2000 resamples, rng(0) per model and dataset). Per-image curves exactly as
   scripts/dec18_headroom.py; every F^max asserted equal to results/dec18_headroom/headroom.json (1e-9).
B. Samba's null votes: the share of the vote's gain that the vote retuned on other SOD models' maps gets,
   (null - SOD) / (vote - SOD), for null_ens2 (SelfReformer, VSCode-S, VST++-B: no SAM) and null_ens (MDSAM in place
   of SelfReformer), same bootstrap. Ratios with a small denominator are unstable; the bootstrap shows how much.
C. PASCAL-S without the images whose ground truth is empty: F^max of the SOD map and the vote for the 7 models, and
   for Samba's head (three runs), with and without them, and the vote's gain with a paired interval.

  python -I scripts/dec24_share_ci.py --workers 30
"""
import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from sodsam import data, metrics

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("selfreformer", "samba", "mdsam", "vscode", "vstpp", "u2net", "u2netp")
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
B = 2000


def _image(id_, m, ds, extra):
    gt = data.load_gt(ds, id_)
    sod = data.read_png(data.run_dir(m, ds, "sod") / f"{id_}.png")
    sam_dir = data.run_dir(m, ds, "sam_mask_zoom")
    sams = [(data.read_png(sam_dir / f"{id_}_{k}.png") > 0).astype(np.uint8) * 255 for k in (1, 2, 3)]
    vote = data.read_png(data.run_dir(m, ds, "gc_zoom") / f"{id_}.png")
    cs = [metrics.f_curve(c, gt) for c in [sod] + sams]
    best = [float(c.max()) for c in cs]
    out = {"sod": cs[0], "oracle": cs[int(np.argmax(best))], "vote": metrics.f_curve(vote, gt)}
    for name, (run, sub) in extra.items():
        out[name] = metrics.f_curve(data.read_png(data.run_dir(run, ds, sub) / f"{id_}.png"), gt)
    out["empty"] = not gt.any()
    return out


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    H = json.loads((ROOT / "results" / "dec18_headroom" / "headroom.json").read_text())
    res = {"b": B, "headroom": {}, "nulls": {}, "pascal_nonempty": {}}
    with Pool(args.workers) as pool:
        for m in MODELS:
            res["headroom"][m] = {}
            for ds in BENCH:
                extra = {}
                if m == "samba":
                    extra = {"null_ens2": ("samba", "gc_null_ens2"), "null_ens": ("samba", "gc_null_ens")}
                    if ds == "PASCAL-S":
                        extra.update({f"head_{s}": (t, "sod") for s, t in enumerate(["samba_hz", "samba_hz_s1", "samba_hz_s2"])})
                ids = data.list_ids(ds)
                R = pool.map(partial(_image, m=m, ds=ds, extra=extra), ids, chunksize=8)
                keys = [k for k in R[0] if k != "empty"]
                C = {k: np.stack([r[k] for r in R]) for k in keys}
                n = len(ids)
                F = {k: float(C[k].mean(0).max()) for k in keys}
                h = H[m][ds]
                for k, hk in (("sod", "sod"), ("vote", "vote"), ("oracle", "oracle_all")):
                    assert abs(F[k] - h[hk]) < 1e-9, (m, ds, k, F[k], h[hk])
                share = (F["vote"] - F["sod"]) / (F["oracle"] - F["sod"])
                assert abs(share - h["vote_share_of_oracle_gain"]) < 1e-9, (m, ds, share)
                rng = np.random.default_rng(0)
                bs, bl, bn = [], [], {"null_ens2": [], "null_ens": []}
                for _ in range(B):
                    w = np.bincount(rng.integers(0, n, size=n), minlength=n) / n
                    Fb = {k: float((w @ C[k]).max()) for k in keys}
                    bs.append((Fb["vote"] - Fb["sod"]) / (Fb["oracle"] - Fb["sod"]))
                    bl.append((Fb["oracle"] - Fb["sod"]) / (1 - Fb["sod"]))
                    for nk in bn:
                        if nk in Fb:
                            bn[nk].append((Fb[nk] - Fb["sod"]) / (Fb["vote"] - Fb["sod"]))
                res["headroom"][m][ds] = {"share": share, "share_ci": ci(bs),
                                          "oracle_share_of_loss": (F["oracle"] - F["sod"]) / (1 - F["sod"]),
                                          "oracle_share_of_loss_ci": ci(bl)}
                if m == "samba":
                    res["nulls"][ds] = {nk: {"Fmax": F[nk], "share_of_vote_gain": (F[nk] - F["sod"]) / (F["vote"] - F["sod"]),
                                             "ci": ci(bn[nk])} for nk in bn}
                print(m, ds, f"share {share:.3f} {ci(bs)}", (f"nulls {res['nulls'][ds]}" if m == "samba" else ""), flush=True)
                if ds == "PASCAL-S":
                    keep = np.array([not r["empty"] for r in R])
                    Ck = {k: C[k][keep] for k in keys}
                    Fk = {k: float(Ck[k].mean(0).max()) for k in keys}
                    nk_ = int(keep.sum())
                    rng = np.random.default_rng(0)
                    g = []
                    for _ in range(B):
                        w = np.bincount(rng.integers(0, nk_, size=nk_), minlength=nk_) / nk_
                        g.append(float((w @ Ck["vote"]).max()) - float((w @ Ck["sod"]).max()))
                    rec = {"n_all": n, "n_nonempty": nk_, "all": {k: F[k] for k in ("sod", "vote")},
                           "nonempty": {k: Fk[k] for k in ("sod", "vote")},
                           "vote_gain_all": F["vote"] - F["sod"], "vote_gain_nonempty": Fk["vote"] - Fk["sod"],
                           "vote_gain_nonempty_ci": ci(g)}
                    if m == "samba":
                        rec["head_all"] = float(np.mean([F[f"head_{s}"] for s in range(3)]))
                        rec["head_nonempty"] = float(np.mean([Fk[f"head_{s}"] for s in range(3)]))
                    res["pascal_nonempty"][m] = rec
                    print(m, "PASCAL-S nonempty", json.dumps(rec), flush=True)
    od = ROOT / "results" / "dec24_share_ci"
    od.mkdir(parents=True, exist_ok=True)
    (od / "share_ci.json").write_text(json.dumps(res, indent=1))
    print("wrote", od / "share_ci.json")


if __name__ == "__main__":
    main()
