"""Dec 23 (draft7 review e, major 5): does the zoom-in crop limit what SAM's masks could add outside the SOD mask?

The paper's prompt (mask_zoom) crops the image to the box of the SOD map at 127/255 enlarged by 25% on each side when
that box covers less than 30% of the image, and SAM's masks are background outside the crop. Per SOD model and
benchmark, with S* the SOD map at its benchmark F^max threshold (as scripts/dec22_reach.py):
  zoomed            share of images that are cropped (the rule of SAM.from_zoom, sodsam.sam_prompting.sod_box)
  crop_viol         zoom masks with pixels outside the crop (must be 0, asserted)
  miss_out_crop     of the ground-truth pixels outside S* (what an added region could recover), the share outside the
                    crop, pooled over the benchmark (zero for uncropped images)
  gt_out_crop_imgs  share of the images whose ground truth has any pixel outside the crop
  oracle / inside / reach with the zoom masks (reproduce results/dec22_reach/reach.json, asserted) and with the same
                    prompt without the crop (mask_soft, the stored whole-image run)

  python -I scripts/dec23_zoom_reach.py --workers 12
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
from sodsam.sam_prompting import sod_box

ROOT = Path(__file__).resolve().parents[1]
INSIDE = 0.95


def crop_of(sod, threshold=127.0, margin=0.25, max_frac=0.3):
    """The crop of SAM.from_zoom (same code path), or None when it falls back to the whole image."""
    h, w = sod.shape
    x0, y0, x1, y1 = sod_box(sod, threshold)
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    if bw * bh > max_frac * h * w or min(bw, bh) < 8:
        return None
    mx, my = int(margin * bw), int(margin * bh)
    return max(0, x0 - mx), max(0, y0 - my), min(w, x1 + 1 + mx), min(h, y1 + 1 + my)


def _sod_curve(id_, m, ds):
    gt = data.load_gt(ds, id_)
    sod = data.read_png(data.run_dir(m, ds, "sod") / f"{id_}.png")
    return metrics.f_curve(sod, gt)


def _oracles(c_sod, sams, gt, s_star):
    c_sam = [metrics.f_curve(k.astype(np.uint8) * 255, gt) for k in sams]
    cs = [c_sod] + c_sam
    best_all = cs[int(np.argmax([c.max() for c in cs]))]
    inside = [k.sum() > 0 and (k & s_star).sum() >= INSIDE * k.sum() for k in sams]
    cs_in = [c_sod] + [c for c, ok in zip(c_sam, inside) if ok]
    best_in = cs_in[int(np.argmax([c.max() for c in cs_in]))]
    return best_all, best_in


def _image(id_, m, ds, thr):
    gt = data.load_gt(ds, id_)
    sod = data.read_png(data.run_dir(m, ds, "sod") / f"{id_}.png")
    x = (metrics._minmax(sod) * 255).astype(np.uint8)
    s_star = x >= thr
    c_sod = metrics.f_curve(sod, gt)
    zoom = [data.read_png(data.run_dir(m, ds, "sam_mask_zoom") / f"{id_}_{k}.png") > 0 for k in (1, 2, 3)]
    soft = [data.read_png(data.run_dir(m, ds, "sam_mask_soft") / f"{id_}_{k}.png") > 0 for k in (1, 2, 3)]
    crop = crop_of(sod)
    inc = np.ones(gt.shape, bool)
    if crop is not None:
        X0, Y0, X1, Y1 = crop
        inc[:] = False
        inc[Y0:Y1, X0:X1] = True
    viol = int(sum((k & ~inc).sum() for k in zoom))
    miss = gt & ~s_star
    za, zi = _oracles(c_sod, zoom, gt, s_star)
    sa, si = _oracles(c_sod, soft, gt, s_star)
    same = all(np.array_equal(a, b) for a, b in zip(zoom, soft))
    return dict(c_sod=c_sod, za=za, zi=zi, sa=sa, si=si, zoomed=crop is not None, viol=viol,
                miss=int(miss.sum()), miss_out=int((miss & ~inc).sum()), gt_out=bool((gt & ~inc).any()),
                same=same)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["samba", "selfreformer"])
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    ref = json.loads((ROOT / "results" / "dec22_reach" / "reach.json").read_text())
    res = {}
    with Pool(args.workers) as pool:
        for m in args.models:
            res[m] = {}
            for ds in data.EVAL_DATASETS:
                ids = data.list_ids(ds)
                sod_mean = np.mean(pool.map(partial(_sod_curve, m=m, ds=ds), ids, chunksize=16), axis=0)
                thr = 255 - int(np.argmax(sod_mean))
                R = pool.map(partial(_image, m=m, ds=ds, thr=thr), ids, chunksize=16)
                F = lambda k: float(np.mean([r[k] for r in R], axis=0).max())   # noqa: E731
                sod, za, zi, sa, si = F("c_sod"), F("za"), F("zi"), F("sa"), F("si")
                r0 = ref[m][ds]
                assert thr == r0["threshold"], (m, ds, thr, r0["threshold"])
                for got, want in ((sod, r0["sod"]), (za, r0["oracle_all"]), (zi, r0["oracle_in"])):
                    assert abs(got - want) < 1e-9, (m, ds, got, want)
                viol = sum(r["viol"] for r in R)
                assert viol == 0, (m, ds, viol)
                zoomed = [r for r in R if r["zoomed"]]
                # uncropped images get the same prompt in both runs: their masks should agree (SAM is run twice)
                same_unzoomed = float(np.mean([r["same"] for r in R if not r["zoomed"]]))
                rec = dict(n=len(ids), threshold=thr, sod=sod, zoomed=len(zoomed) / len(ids),
                           miss_out_crop=sum(r["miss_out"] for r in R) / max(sum(r["miss"] for r in R), 1),
                           gt_out_crop_imgs=float(np.mean([r["gt_out"] for r in R])),
                           same_masks_unzoomed=same_unzoomed,
                           zoom=dict(oracle=za, inside=zi, reach=(zi - sod) / (za - sod)),
                           nozoom=dict(oracle=sa, inside=si, reach=(si - sod) / (sa - sod)))
                res[m][ds] = rec
                print(f"{m} {ds} zoomed {rec['zoomed']:.1%} miss outside crop {rec['miss_out_crop']:.2%} "
                      f"gt outside crop (imgs) {rec['gt_out_crop_imgs']:.1%} same(unzoomed) {same_unzoomed:.1%} | "
                      f"oracle gain zoom {za - sod:+.4f} nozoom {sa - sod:+.4f} | reach zoom {rec['zoom']['reach']:.1%} "
                      f"nozoom {rec['nozoom']['reach']:.1%}", flush=True)
    od = ROOT / "results" / "dec23_zoom_reach"
    od.mkdir(parents=True, exist_ok=True)
    (od / "zoom_reach.json").write_text(json.dumps(res, indent=1))
    print("check ok: sod, oracle, inside = dec22_reach; no zoom mask outside its crop; wrote", od / "zoom_reach.json")


if __name__ == "__main__":
    main()
