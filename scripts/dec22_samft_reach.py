"""Dec 22 (draft7 review): do the box-prompt adapted SAM decoders add regions outside the SOD mask?

For each adapted decoder (output/<tag>/<ds>/sod, Samba's maps refined by finetune_sam_decoder.py --prompt logit_box):
  S*   Samba's map binarized at its benchmark F^max threshold (as in scripts/dec22_reach.py, asserted equal to
       results/dec22_reach/reach.json)
  D*   the decoder's map binarized at its own benchmark F^max threshold
  out_px_share   pixels of D* outside S*, pooled, as a share of D*'s pixels
  adds_images    share of images where D* adds outside S* more than 1% of the area of S*
  gain_out       F^max gain of D* over S* that comes from the added pixels: F of (D* restricted to S*) vs F of D*,
                 each as F^max of the benchmark-mean curve of the binary map (F(D*) <= F^max of the soft map, asserted)
Check (asserted 1e-9): F^max(decoder) - F^max(Samba) equals F_diff of results/dec22_samft_p2/<tag>_boot.json.

  python -I scripts/dec22_samft_reach.py --workers 15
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
TAGS = ["samba_samft_p2", "samba_oof_samft_p2", "samba_oof_samft_lora_p2"]


def _curves(id_, tag, ds):
    gt = data.load_gt(ds, id_)
    s = data.read_png(data.run_dir("samba", ds, "sod") / f"{id_}.png")
    d = data.read_png(data.run_dir(tag, ds, "sod") / f"{id_}.png")
    return metrics.f_curve(s, gt), metrics.f_curve(d, gt)


def _image(id_, tag, ds, ts, td):
    gt = data.load_gt(ds, id_)
    s = data.read_png(data.run_dir("samba", ds, "sod") / f"{id_}.png")
    d = data.read_png(data.run_dir(tag, ds, "sod") / f"{id_}.png")
    s_star = (metrics._minmax(s) * 255).astype(np.uint8) >= ts
    d_star = (metrics._minmax(d) * 255).astype(np.uint8) >= td
    out = int((d_star & ~s_star).sum())
    f_d = metrics.f_curve(d_star.astype(np.uint8) * 255, gt)
    f_in = metrics.f_curve((d_star & s_star).astype(np.uint8) * 255, gt)
    return out, int(d_star.sum()), out > 0.01 * max(int(s_star.sum()), 1), f_d, f_in


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tags", nargs="+", default=TAGS)
    ap.add_argument("--out", default="samft_reach.json")
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    reach = json.loads((ROOT / "results" / "dec22_reach" / "reach.json").read_text())
    res = {}
    with Pool(args.workers) as pool:
        for tag in args.tags:
            boot = json.loads((ROOT / "results" / "dec22_samft_p2" / f"{tag}_boot.json").read_text())
            res[tag] = {}
            for ds in data.EVAL_DATASETS:
                ids = data.list_ids(ds)
                C = pool.map(partial(_curves, tag=tag, ds=ds), ids, chunksize=16)
                cs = np.mean([c[0] for c in C], axis=0)
                cd = np.mean([c[1] for c in C], axis=0)
                ts, td = 255 - int(np.argmax(cs)), 255 - int(np.argmax(cd))
                assert ts == reach["samba"][ds]["threshold"], (ds, ts)
                assert abs(cs.max() - reach["samba"][ds]["sod"]) < 1e-9
                diff = cd.max() - cs.max()
                assert abs(diff - boot[f"x-sod/{ds}"]["F_diff"]) < 1e-9, (tag, ds, diff, boot[f"x-sod/{ds}"]["F_diff"])
                R = pool.map(partial(_image, tag=tag, ds=ds, ts=ts, td=td), ids, chunksize=16)
                f_bin = float(np.mean([r[3] for r in R], axis=0).max())
                f_in = float(np.mean([r[4] for r in R], axis=0).max())
                assert f_bin <= cd.max() + 1e-12, (tag, ds, f_bin, cd.max())
                rec = dict(n=len(ids), samba_threshold=ts, decoder_threshold=td, samba_F=float(cs.max()),
                           decoder_F=float(cd.max()), gain=float(diff),
                           out_px_share=float(sum(r[0] for r in R) / max(sum(r[1] for r in R), 1)),
                           adds_images=float(np.mean([r[2] for r in R])),
                           F_binarized=f_bin, F_inside_only=f_in, gain_from_added=f_bin - f_in)
                res[tag][ds] = rec
                print(f"{tag} {ds} thr S {ts} D {td} gain {diff:+.4f} | D* px outside S* {rec['out_px_share']:.2%}, "
                      f"images adding >1% {rec['adds_images']:.1%}, F(D*) {f_bin:.4f} F(D* in S*) {f_in:.4f} "
                      f"from added {f_bin - f_in:+.4f}", flush=True)
    print("check ok: thresholds = reach.json, gains = samft_p2 boot F_diff")
    od = ROOT / "results" / "dec22_samft_reach"
    od.mkdir(parents=True, exist_ok=True)
    (od / args.out).write_text(json.dumps(res, indent=1))
    print("wrote", od / args.out)


if __name__ == "__main__":
    main()
