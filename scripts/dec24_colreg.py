"""Dec 24 (review dec24e M1): SAM-free stand-ins for SAM's three masks, so that a fusion head trained on DUTS-TR with
them tells how much of the DUTS-TR head's gain needs SAM and how much any image-specific regions give.

Per image, the colour regions of scripts/dec23_degrade_samba.py (the image at most 320 px on its longer side, k-means
in Lab with k = 4, 8 and 16, k-means++, 3 attempts, seeded by the id; every 8-connected component of a cluster is a
region, here all of them so that they partition the image). For each k, the SOD map (resized to the small image, area
interpolation) is averaged over each region, which gives a soft map snapped to the colour regions:
  <id>_k_p.png   the region means (uint8), the stand-in of SAM's probability map, k = 1, 2, 3 for 4, 8, 16 clusters
  <id>_k.png     the region means >= 128 (0/255), the stand-in of SAM's mask
both upsampled to the image (nearest), written to output/<sod model>/<ds>/sam_colreg, so that train_head.py and
pipeline.load_inputs read them with --prompt colreg. For DUTS-TR the SOD model is samba_oof (out-of-fold maps); the
other datasets of samba_oof link to samba's.

  python -I scripts/dec24_colreg.py --sod-model samba_oof --datasets DUTS-TR MSOD MSRA-B1K DUTS-TE ... --workers 30
"""
import argparse
import hashlib
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

from sodsam import data

KS = (4, 8, 16)


def colreg(img, sod, ds, id_):
    H, W = sod.shape
    assert img.shape[:2] == (H, W), (ds, id_, img.shape, sod.shape)
    s = min(1.0, 320 / max(H, W))
    size = (max(1, round(W * s)), max(1, round(H * s)))
    small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    m = cv2.resize(sod.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    seed = int(hashlib.md5(f"col/{ds}/{id_}".encode()).hexdigest()[:7], 16)   # as dec23_degrade_samba.color_regions
    out = []
    for k in KS:
        cv2.setRNGSeed(seed + k)
        _, lab_ids, _ = cv2.kmeans(lab, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 3,
                                   cv2.KMEANS_PP_CENTERS)
        lbl = lab_ids.reshape(small.shape[:2])
        reg = np.zeros(lbl.shape, np.int64)
        nxt = 0
        for c in range(k):
            n, cc = cv2.connectedComponents((lbl == c).astype(np.uint8), connectivity=8)
            sel = cc > 0
            reg[sel] = cc[sel] - 1 + nxt
            nxt += n - 1
        cnt = np.bincount(reg.ravel(), minlength=nxt)
        assert cnt.min() > 0 and cnt.sum() == reg.size, (ds, id_, k)
        mean = np.bincount(reg.ravel(), weights=m.ravel(), minlength=nxt) / cnt
        p = np.clip(np.rint(mean[reg]), 0, 255).astype(np.uint8)
        out.append(cv2.resize(p, (W, H), interpolation=cv2.INTER_NEAREST))
    return out


def _image(id_, ds, sod_model, odir):
    img = data.load_image(ds, id_)
    sod = data.read_png(data.run_dir(sod_model, ds, "sod") / f"{id_}.png")
    ps = colreg(img, sod, ds, id_)
    for k, p in enumerate(ps, 1):
        data.write_png(odir / f"{id_}_{k}_p.png", p)
        data.write_png(odir / f"{id_}_{k}.png", ((p >= 128) * 255).astype(np.uint8))
    return id_, [float((p >= 128).mean()) for p in ps]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", default="samba_oof")
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    for ds in args.datasets:
        odir = data.run_dir(args.sod_model, ds, "sam_colreg")
        assert not odir.exists(), odir
        odir.mkdir(parents=True)
        ids = data.list_ids(ds)
        with Pool(args.workers) as pool:
            res = pool.map(partial(_image, ds=ds, sod_model=args.sod_model, odir=odir), ids, chunksize=8)
        assert len(res) == len(ids)
        fg = np.array([r[1] for r in res])
        (odir / "scores.json").write_text(json.dumps({r[0]: [1.0, 1.0, 1.0] for r in res}))
        print(ds, len(ids), "mean foreground share per k", np.round(fg.mean(0), 4).tolist(), flush=True)


if __name__ == "__main__":
    main()
