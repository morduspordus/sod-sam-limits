"""Dec 20 CVIU reviews (all seven): the oracle and the vote's share of it with the box + logit prompt (P2).

The paper's oracle analyses (Tables 2, 6, S6, S21) use SAM's masks of the paper's prompt (mask_zoom). Here, for each SOD
model with stored P2 masks (output/<sod>/<ds>/sam_mask_zoom_logit_box), per benchmark image the F curves
(metrics.f_curve, all images, an empty GT scoring a zero curve) of
  sod          the SOD map (output/<sod>/<ds>/sod)
  vote_zoom    the paper's vote (stored output/<sod>/<ds>/gc_zoom)
  vote_p2      the vote retuned on the P2 masks (fusion2.fuse2 with the tune2 json of dec18_box_eval.py, P2)
  conf_p2      SAM's most confident P2 mask
and three oracles, each picking per image, with the ground truth, the candidate whose F curve has the highest maximum
(as dec18_headroom.py, oracle_all): over the SOD map and SAM's three zoom masks (oracle_zoom), over the SOD map and the
three P2 masks (oracle_p2), and over the SOD map and all six masks (oracle_both).
Per benchmark: F^max of each, the oracle gains, the vote's share of each oracle's gain, and the oracle's gain as a share
of the SOD map's loss 1 - F^max. Paired bootstrap (2000 resamples of the images, rng(0) per benchmark) of
oracle_p2 - oracle_zoom and of the share difference.

Checks (asserted, 1e-9): sod, vote_zoom and oracle_zoom reproduce results/dec18_headroom/headroom.json, and vote_p2
and conf_p2 reproduce results/dec18_boxprompt/eval_<sod>.json (P2).

  python -I scripts/dec20_p2_oracle.py --sod-model samba --workers 8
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
OUT = ROOT / "results" / "dec20_p2"
P2 = "mask_zoom_logit_box"
CURVES = ("sod", "vote_zoom", "vote_p2", "conf_p2", "oracle_zoom", "oracle_p2", "oracle_both")


def _masks(sod_model, ds, sub, id_):
    d = data.run_dir(sod_model, ds, sub)
    return [(data.read_png(d / f"{id_}_{k}.png") > 0).astype(np.uint8) * 255 for k in (1, 2, 3)]


def _best(cs):
    return cs[int(np.argmax([c.max() for c in cs]))]          # ties go to the first (the SOD map)


def _image(id_, sod_model, ds, model, params, scores):
    gt = data.load_gt(ds, id_)
    sod = data.read_png(data.run_dir(sod_model, ds, "sod") / f"{id_}.png")
    c_sod = metrics.f_curve(sod, gt)
    c_zoom = [metrics.f_curve(m, gt) for m in _masks(sod_model, ds, "sam_mask_zoom", id_)]
    c_p2 = [metrics.f_curve(m, gt) for m in _masks(sod_model, ds, f"sam_{P2}", id_)]
    vote_zoom = data.read_png(data.run_dir(sod_model, ds, "gc_zoom") / f"{id_}.png")
    inp = pipeline.load_inputs(sod_model, ds, P2, id_, scores)
    assert np.array_equal(inp["sod"], sod)
    vote_p2 = fuse2(prepare(inp), *model, params)
    conf_p2 = inp["sam"][int(np.argmax(inp["scores"]))].astype(np.uint8) * 255
    return np.stack([c_sod, metrics.f_curve(vote_zoom, gt), metrics.f_curve(vote_p2, gt), metrics.f_curve(conf_p2, gt),
                     _best([c_sod] + c_zoom), _best([c_sod] + c_p2), _best([c_sod] + c_zoom + c_p2)]).astype(np.float64)


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=None, help="first N ids per benchmark (smoke test, no checks)")
    args = ap.parse_args()
    m = args.sod_model
    tj = json.loads((ROOT / "results" / "dec18_boxprompt" /
                     f"{m}_MSOD+MSRA-B1K+MSRA-B4K_{P2}_linear_paper_binary_all.json").read_text())
    assert tj["prompt"] == P2 and tj["args"]["sod_model"] == m and tj["tune"]["n"] == 5167, "not the P2 vote of the paper"
    model, params = tuple(tj["model"]), tj["params"]
    ref_head = json.loads((ROOT / "results" / "dec18_headroom" / "headroom.json").read_text())[m]
    ref_box = json.loads((ROOT / "results" / "dec18_boxprompt" / f"eval_{m}.json").read_text())
    assert ref_box["params"]["P2"] == params, "eval_<sod>.json used other P2 parameters"
    out = {"sod_model": m, "params_p2": params, "b": args.b, "limit": args.limit, "datasets": {}}
    checked = []
    with Pool(args.workers) as pool:
        for ds in data.EVAL_DATASETS:
            ids = data.list_ids(ds)[:args.limit]
            scores = pipeline.load_scores(m, ds, P2)
            C = np.stack(pool.map(partial(_image, sod_model=m, ds=ds, model=model, params=params, scores=scores),
                                  ids, chunksize=8))                                  # n x curves x 256
            n = len(ids)
            f = dict(zip(CURVES, C.mean(0).max(-1)))
            if args.limit is None:
                for k, rk in (("sod", "sod"), ("vote_zoom", "vote"), ("oracle_zoom", "oracle_all")):
                    assert abs(f[k] - ref_head[ds][rk]) < 1e-9, (ds, k, f[k], ref_head[ds][rk])
                for k, rk in (("vote_p2", "vote_P2"), ("conf_p2", "conf_P2")):
                    assert abs(f[k] - ref_box["datasets"][ds]["Fmax"][rk]) < 1e-9, (ds, k)
                checked.append(f"{ds}: sod/vote_zoom/oracle_zoom = headroom.json, vote_p2/conf_p2 = eval_{m}.json")
            rng = np.random.default_rng(0)
            idx = rng.integers(0, n, size=(args.b, n))
            fb = np.stack([C[ix].mean(0).max(-1) for ix in idx])                       # b x curves
            col = {c: j for j, c in enumerate(CURVES)}

            def share(v, o, F):
                return (F[..., col[v]] - F[..., col["sod"]]) / (F[..., col[o]] - F[..., col["sod"]])

            F0 = np.array([f[c] for c in CURVES])
            rec = {"n": n, "Fmax": {c: float(v) for c, v in f.items()}}
            for o in ("oracle_zoom", "oracle_p2", "oracle_both"):
                rec[o] = {"gain": float(f[o] - f["sod"]), "share_of_loss": float((f[o] - f["sod"]) / (1 - f["sod"])),
                          "vote_zoom_share": float(share("vote_zoom", o, F0)),
                          "vote_p2_share": float(share("vote_p2", o, F0))}
            d = fb[:, col["oracle_p2"]] - fb[:, col["oracle_zoom"]]
            rec["oracle_p2-oracle_zoom"] = {"diff": float(f["oracle_p2"] - f["oracle_zoom"]), "ci": ci(d)}
            ds_ = share("vote_p2", "oracle_p2", fb) - share("vote_zoom", "oracle_zoom", fb)
            rec["share_p2-share_zoom"] = {"diff": float(rec["oracle_p2"]["vote_p2_share"] - rec["oracle_zoom"]["vote_zoom_share"]),
                                          "ci": ci(ds_)}
            out["datasets"][ds] = rec
            print(f"{m} {ds} n={n} " + " ".join(f"{c} {v:.4f}" for c, v in f.items()), flush=True)
            for o in ("oracle_zoom", "oracle_p2", "oracle_both"):
                r = rec[o]
                print(f"   {o:11s} gain {r['gain']:+.4f}  of loss {r['share_of_loss']:.1%}  "
                      f"vote_zoom share {r['vote_zoom_share']:.1%}  vote_p2 share {r['vote_p2_share']:.1%}", flush=True)
            for k in ("oracle_p2-oracle_zoom", "share_p2-share_zoom"):
                r = rec[k]
                print(f"   {k:22s} {r['diff']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]", flush=True)
    out["checked"] = checked
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / (f"{m}.json" if args.limit is None else f"{m}_lim{args.limit}.json")
    p.write_text(json.dumps(out, indent=1))
    print("checks:", *checked, sep="\n  ")
    print("wrote", p)


if __name__ == "__main__":
    main()
