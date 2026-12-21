"""SAM-free "prompts" for nulls of the vote (Dec 9 reviews, TPAMI W1): three binary masks and probability maps per
image in the layout of run_sam.py (output/<sod>/<ds>/sam_<name>/<id>_{1,2,3}.png, _p.png, scores.json), so that
tune2.py and fuse_eval.py run on them unchanged with --prompt <name>.

  null_perm  SAM's three masks and probabilities (zoom-in prompt) of ANOTHER image of the same dataset
             (a derangement: a seeded shuffle, each image takes the next one's), resized to this image.
             Same mask statistics as SAM's, no information about this image.
  null_tta   the SOD model's own test-time variants (output/<sod>_tta_<v>/<ds>/sod, v = flip, s384, s512),
             each binarized at half its maximum as the paper binarizes the SOD map; probability = the map.
  null_ens   the maps of three other SOD models (MDSAM, VSCode-S, VST++-B: output/<m>/<ds>/sod), binarized
             at half their maximum; probability = the map.
  null_ens2  as null_ens with SelfReformer in place of MDSAM (which is built on SAM): no SAM anywhere.
Scores are fixed (1, .99, .98), so "SAM's most confident mask" is the first variant.

  python -I scripts/make_null_prompts.py --sod-model samba --kind perm tta ens --datasets MSOD MSRA-B1K ...
"""
import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

from sodsam import data

SOURCES = {"tta": lambda sod: [f"{sod}_tta_{v}" for v in ("flip", "s384", "s512")],
           "ens": lambda sod: ["mdsam", "vscode", "vstpp"],
           # Dec 14 (CVIU review M3): MDSAM is built on SAM, so a control without any SAM: SelfReformer in its place
           # Dec 21 (CVIU review, major 4): the same control for VST++-B, which takes Samba in its own place. The first
           # three of the list other than the refined model, so Samba's sources are unchanged.
           "ens2": lambda sod: [m for m in ("selfreformer", "vscode", "vstpp", "samba") if m != sod][:3]}
FIXED_SCORES = [1.0, 0.99, 0.98]


def half_max(m):
    """The paper's SOD mask: the map at half its maximum (review_eval.binarize)."""
    return m.astype(np.float64) / m.max() >= 127 / 255 if m.max() > 0 else np.zeros(m.shape, bool)


def derangement(ids, seed=0):
    order = list(np.random.default_rng(seed).permutation(len(ids)))
    return {ids[order[j]]: ids[order[(j + 1) % len(order)]] for j in range(len(order))}


def _perm(id_, src_id, sod, ds, out):
    h, w = data.load_gt(ds, id_).shape
    src = data.run_dir(sod, ds, "sam_mask_zoom")
    for k in (1, 2, 3):
        m = data.read_png(src / f"{src_id}_{k}.png")
        p = data.read_png(src / f"{src_id}_{k}_p.png")
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            p = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
        data.write_png(out / f"{id_}_{k}.png", (m > 0).astype(np.uint8) * 255)
        data.write_png(out / f"{id_}_{k}_p.png", p)


def _maps(id_, models, ds, out):
    h, w = data.load_gt(ds, id_).shape
    for k, mdl in enumerate(models, 1):
        m = data.read_png(data.run_dir(mdl, ds, "sod") / f"{id_}.png")
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        data.write_png(out / f"{id_}_{k}.png", half_max(m).astype(np.uint8) * 255)
        data.write_png(out / f"{id_}_{k}_p.png", m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", required=True)
    ap.add_argument("--kind", nargs="+", required=True, choices=("perm", "tta", "ens", "ens2"))
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    for kind in args.kind:
        for ds in args.datasets:
            ids = data.list_ids(ds)
            out = data.run_dir(args.sod_model, ds, f"sam_null_{kind}")
            out.mkdir(parents=True, exist_ok=True)
            if kind == "perm":
                src_scores = json.loads((data.run_dir(args.sod_model, ds, "sam_mask_zoom") / "scores.json").read_text())
                perm = derangement(ids)
                assert all(perm[i] != i for i in ids) and sorted(perm.values()) == sorted(ids)
                with Pool(args.workers) as pool:
                    pool.starmap(partial(_perm, sod=args.sod_model, ds=ds, out=out), [(i, perm[i]) for i in ids],
                                 chunksize=32)
                scores = {i: src_scores[perm[i]] for i in ids}
                (out / "perm.json").write_text(json.dumps(perm))
            else:
                models = SOURCES[kind](args.sod_model)
                assert args.sod_model not in models and len(models) == 3, models
                print(f"null_{kind} {args.sod_model} {ds}: sources {models}", flush=True)
                missing = [m for m in models if not data.run_dir(m, ds, "sod").exists()]
                if missing:
                    raise FileNotFoundError(f"{ds}: no maps for {missing}")
                with Pool(args.workers) as pool:
                    pool.map(partial(_maps, models=models, ds=ds, out=out), ids, chunksize=32)
                scores = {i: FIXED_SCORES for i in ids}
            (out / "scores.json").write_text(json.dumps(scores))
            n = len(list(out.glob("*_3_p.png")))
            assert n == len(ids), (ds, kind, n, len(ids))
            print(f"null_{kind} {ds}: {n} images", flush=True)


if __name__ == "__main__":
    main()
