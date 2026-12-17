"""Dec 18: agreement of two SAM runs of the same prompt (e.g. the paper's stored mask_zoom masks and a rerun with the
Dec 18 code, run_sam.py --suffix _chk18), per image and mask: identical masks, pixel agreement, IoU, score difference,
and the same for the probability maps where both have them. Fails when the mean IoU is below --min-iou.

  python -I scripts/dec18_mask_check.py --sod-model samba --dataset MSOD --a sam_mask_zoom --b sam_mask_zoom_chk18
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from sodsam import data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--min-iou", type=float, default=0.99)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    da, db = data.run_dir(args.sod_model, args.dataset, args.a), data.run_dir(args.sod_model, args.dataset, args.b)
    sa, sb = json.loads((da / "scores.json").read_text()), json.loads((db / "scores.json").read_text())
    ids = sorted(sb)
    assert set(ids) <= set(sa), "ids of b missing in a"
    same, agree, ious, dsc, conf_same, pdiff = [], [], [], [], [], []
    for i in ids:
        conf_same.append(int(np.argmax(sa[i])) == int(np.argmax(sb[i])))
        dsc.append(np.max(np.abs(np.subtract(sa[i], sb[i]))))
        for k in (1, 2, 3):
            A = data.read_png(da / f"{i}_{k}.png") > 0
            B = data.read_png(db / f"{i}_{k}.png") > 0
            same.append(np.array_equal(A, B))
            agree.append(float((A == B).mean()))
            u = np.count_nonzero(A | B)
            ious.append(np.count_nonzero(A & B) / u if u else 1.0)
            pa, pb = da / f"{i}_{k}_p.png", db / f"{i}_{k}_p.png"
            if pa.exists() and pb.exists():
                pdiff.append(float(np.abs(data.read_png(pa).astype(int) - data.read_png(pb).astype(int)).max()))
    res = {"sod_model": args.sod_model, "dataset": args.dataset, "a": args.a, "b": args.b, "n_images": len(ids),
           "share_masks_identical": float(np.mean(same)), "pixel_agreement_mean": float(np.mean(agree)),
           "iou_mean": float(np.mean(ious)), "iou_min": float(np.min(ious)),
           "share_same_most_confident": float(np.mean(conf_same)), "score_absdiff_max": float(np.max(dsc)),
           "prob_absdiff_max_mean": float(np.mean(pdiff)) if pdiff else None}
    print(json.dumps(res, indent=1), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1))
    assert res["iou_mean"] >= args.min_iou, "the rerun does not reproduce the stored masks"


if __name__ == "__main__":
    main()
