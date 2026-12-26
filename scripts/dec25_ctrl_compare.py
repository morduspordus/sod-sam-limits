"""Dec 25 (reviews dec25b): the two controls against their counterparts, nested over runs (three runs per rung).

DINOv2 control: the DUTS-TR out-of-fold head with a DINOv2 ViT-L/14 embedding (PCA to 256 channels) in place of SAM's
image embedding (samba_hz_oof_dino_s*), against the head with SAM's embedding (oofemb) and the head without one (oof).
Fresh-decoder control: SAM's encoder with LoRA and a re-initialized mask decoder (samba_oof_freshdec_lora_s*), against
LoRA with SAM's pretrained decoder (lora) and the fine-tuned pretrained decoder alone (dec).

Scored by F^max and at validation thresholds (each map binarized at the threshold that maximizes its mean F over MSOD +
MSRA-B1K; Samba's 231 and the existing runs' thresholds from heldout_holm_ftune.json, the new runs' computed here the same
way). Paired bootstrap over images (2000 resamples, rng 0 per dataset), each resample drawing one run per rung.
Checks: the Samba map's and the existing runs' F^max equal bench_checks.json (benchmarks) and heldout_holm.json (held-out
group means), 1e-9; every new run's F^max equals its stored value (results/head or results/samft/<tag>.json, 1e-3: maps
are stored as 8-bit PNGs).

  python -I scripts/dec25_ctrl_compare.py --workers 8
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

from sodsam import data, metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
HELD = ["HRSOD-TE-1k", "UHRSD-TE-1k", "THUR15K"]
TUNE_SETS = ["MSOD", "MSRA-B1K"]
GROUPS = {"oof": [f"samba_hz_oof_s{s}" for s in range(3)],
          "oofemb": [f"samba_hz_oof_emb_s{s}" for s in range(3)],
          "dino": [f"samba_hz_oof_dino_s{s}" for s in range(3)],
          "dec": ["samba_oof_samft", "samba_oof_samft_s1", "samba_oof_samft_s2"],
          "lora": [f"samba_oof_samft_lora_s{s}" for s in range(3)],
          "fresh": [f"samba_oof_freshdec_lora_s{s}" for s in range(3)]}
NEW = ["dino", "fresh"]
PAIRS = [("dino", "oofemb"), ("dino", "oof"), ("oofemb", "oof"), ("fresh", "lora"), ("fresh", "dec"),
         ("dino", "sod"), ("oofemb", "sod"), ("oof", "sod"), ("fresh", "sod"), ("lora", "sod"), ("dec", "sod")]


def register(names):
    for n in names:
        if n not in data.DATASETS:
            data.DATASETS[n] = (f"{n}/images", f"{n}/masks")


def tag_for(g, t, ds):
    # the held-out maps of the frozen-SAM DUTS-TR heads were written under a _ho tag (dec23_heldout_eval.py)
    return t + "_ho" if ds in HELD and g in ("oof", "oofemb") else t


def _curves(id_, ds, cols):
    gt = data.load_gt(ds, id_)
    return np.stack([metrics.f_curve(data.read_png(data.run_dir(t, ds, "sod") / f"{id_}.png"), gt) for t in cols])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--smoke", type=int, default=0, help="first N images per set, no stored-value checks, dino s2 -> s1")
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    if args.smoke:
        GROUPS["dino"][2] = GROUPS["dino"][1]
        GROUPS["fresh"][2] = GROUPS["fresh"][1]
    lim = (lambda ids: ids[:args.smoke]) if args.smoke else (lambda ids: ids)
    register(HELD)
    thr = dict(json.loads((ROOT / "results" / "dec24_heldout_holm" / "heldout_holm_ftune.json").read_text())["thresholds"])
    bench_ref = json.loads((ROOT / "results" / "dec25_bench_checks" / "bench_checks.json").read_text())["datasets"]
    held_ref = json.loads((ROOT / "results" / "dec24_heldout_holm" / "heldout_holm.json").read_text())["datasets"]
    keys = ["sod"] + [f"{g}_{j}" for g, rs in GROUPS.items() for j in range(len(rs))]
    res = {"b": args.b, "datasets": {}}
    with Pool(args.workers) as pool:
        for g in NEW:                                   # validation thresholds of the new runs
            for j, t in enumerate(GROUPS[g]):
                cur = []
                for ds in TUNE_SETS:
                    ids = lim(data.list_ids(ds))
                    cur.append(np.stack(pool.map(partial(_curves, ds=ds, cols=[t]), ids, chunksize=16))[:, 0])
                thr[f"{g}_{j}"] = 255 - int(np.argmax(np.concatenate(cur).mean(0)))
        res["thresholds"] = {k: thr[k] for k in keys}
        print("thresholds:", json.dumps(res["thresholds"]), flush=True)
        tidx = np.array([255 - thr[k] for k in keys])
        off, o = {}, 1
        for g, rs in GROUPS.items():
            off[g] = (o, len(rs))
            o += len(rs)
        nchk = 0
        for ds in BENCH + HELD:
            ids = lim(data.list_ids(ds))
            cols = ["samba"] + [tag_for(g, t, ds) for g, rs in GROUPS.items() for t in rs]
            C = np.stack(pool.map(partial(_curves, ds=ds, cols=cols), ids, chunksize=8))      # n x K x 256
            n = len(ids)
            Fm = C.mean(0).max(-1)
            if args.smoke:
                pass
            elif ds in BENCH:
                rk = bench_ref[ds]["keys"]
                for k in keys:
                    if k.split("_")[0] in NEW:
                        continue
                    if k in rk:
                        assert abs(Fm[keys.index(k)] - bench_ref[ds]["Fmax"][rk.index(k)]) < 1e-9, (ds, k)
                        nchk += 1
            else:
                assert abs(Fm[0] - held_ref[ds]["Fmax"]["sod"]) < 1e-9, (ds, "sod")
                for g in ("oof", "oofemb", "dec", "lora"):
                    a, k = off[g]
                    assert abs(Fm[a:a + k].mean() - held_ref[ds]["Fmax"][g]) < 1e-9, (ds, g)
                    nchk += 1
            for g in (NEW if not args.smoke else []):
                for j, t in enumerate(GROUPS[g]):
                    sub = "head" if g == "dino" else "samft"
                    s = json.loads((ROOT / "results" / sub / f"{t}.json").read_text())["test"][ds]["Fmax"]
                    a = off[g][0] + j
                    assert abs(Fm[a] - s) < 1e-3, (ds, t, Fm[a], s)
                    nchk += 1
            V = C[np.arange(n)[:, None], np.arange(C.shape[1])[None], tidx[None]]               # n x K

            def stats(m, pick=None):
                def grp(g):
                    a, k = off[g]
                    return float(m[a + pick[g]]) if pick is not None else float(np.mean(m[a:a + k]))
                val = {"sod": float(m[0]), **{g: grp(g) for g in GROUPS}}
                return {f"{a}-{b}": val[a] - val[b] for a, b in PAIRS}, val

            rec = {"n": n}
            pt = {"fmax": stats(Fm), "ftune": stats(V.mean(0))}
            rng = np.random.default_rng(0)
            bs = {meas: {k: [] for k in pt[meas][0]} for meas in pt}
            for _ in range(args.b):
                w = np.bincount(rng.integers(0, n, size=n), minlength=n) / n
                pick = {g: int(rng.integers(0, len(rs))) for g, rs in GROUPS.items()}
                for meas, m in (("fmax", np.tensordot(w, C, axes=(0, 0)).max(-1)), ("ftune", w @ V)):
                    d, _ = stats(m, pick)
                    for k, v in d.items():
                        bs[meas][k].append(v)
            for meas in pt:
                rec[meas] = {"means": pt[meas][1],
                             **{k: {"mean": v, "ci": [float(x) for x in np.percentile(bs[meas][k], [2.5, 97.5])]}
                                for k, v in pt[meas][0].items()}}
                print(ds, meas, " | ".join(f"{k} {rec[meas][k]['mean']:+.4f} [{rec[meas][k]['ci'][0]:+.4f}, "
                                           f"{rec[meas][k]['ci'][1]:+.4f}]" for k in pt[meas][0]), flush=True)
            res["datasets"][ds] = rec
    od = ROOT / "results" / "dec25_ctrl_compare"
    od.mkdir(parents=True, exist_ok=True)
    out = od / ("ctrl_compare.json" if not args.smoke else "ctrl_compare_smoke.json")
    out.write_text(json.dumps(res, indent=1))
    print(f"check ok: {nchk} F^max values = stored; wrote {out}")


if __name__ == "__main__":
    main()
