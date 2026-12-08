"""Contact sheet of examples where the SOD model is good, medium, and bad (per-image F of its map), with the
image, the ground truth, the SOD map, SAM's most confident mask (zoom-in prompt), the fusion head, and the vote
(graph cut). Each tile is labeled with its per-image F (max over thresholds).

  python -I scripts/examples_sheet.py --sod-model samba --dataset DUTS-TE --per-bin 3 --out sheet.png
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

from sodsam import data, metrics

BINS = {"good": (0.95, 1.01), "medium": (0.80, 0.90), "bad": (0.30, 0.65)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", default="samba")
    ap.add_argument("--dataset", default="DUTS-TE")
    ap.add_argument("--per-bin", type=int, default=3)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=200)
    args = ap.parse_args()
    m, ds = args.sod_model, args.dataset
    scores = json.loads((data.run_dir(m, ds, "sam_mask_zoom") / "scores.json").read_text())
    ids = data.list_ids(ds)
    rng = np.random.default_rng(args.seed)
    f_sod = {}
    for i in rng.permutation(ids)[:1500]:
        gt = data.load_gt(ds, i)
        if gt.any():
            f_sod[i] = float(metrics.f_curve(data.read_png(data.run_dir(m, ds, "sod") / f"{i}.png"), gt).max())
    rows, S = [], args.size
    font = cv2.FONT_HERSHEY_SIMPLEX
    cols = ["image", "ground truth", f"{m} map", "SAM (most conf.)", "fusion head", "vote (graph cut)"]
    for name, (lo, hi) in BINS.items():
        pick = [i for i, f in f_sod.items() if lo <= f < hi][:args.per_bin]
        for i in pick:
            gt = data.load_gt(ds, i)
            img = data.load_image(ds, i)
            sod = data.read_png(data.run_dir(m, ds, "sod") / f"{i}.png")
            k = int(np.argmax(scores[i]))
            sam = data.read_png(data.run_dir(m, ds, "sam_mask_zoom") / f"{i}_{k + 1}.png")
            head = data.read_png(data.OUT_ROOT / f"{m}_hz" / ds / "sod" / f"{i}.png")
            vote = data.read_png(data.run_dir(m, ds, "gc_zoom") / f"{i}.png")
            maps = [img, gt.astype(np.uint8) * 255, sod, sam, head, vote]
            labels = [f"{name}  {i[-8:]}", "", *(f"F={metrics.f_curve(x, gt).max():.3f}" for x in maps[2:])]
            tiles = []
            for a, lab in zip(maps, labels):
                a = a if a.ndim == 3 else np.repeat(a[..., None], 3, 2)
                h, w = a.shape[:2]
                s = S / max(h, w)
                a = cv2.resize(a, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
                t = np.full((S + 22, S, 3), 255, np.uint8)
                t[:a.shape[0], :a.shape[1]] = a
                cv2.putText(t, lab, (3, S + 16), font, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
                tiles.append(np.pad(t, ((2, 2), (2, 2), (0, 0)), constant_values=255))
            rows.append(np.concatenate(tiles, 1))
    head_row = np.full((26, rows[0].shape[1], 3), 255, np.uint8)
    for j, c in enumerate(cols):
        cv2.putText(head_row, c, (j * (S + 4) + 5, 18), font, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    sheet = np.concatenate([head_row] + rows, 0)
    cv2.imwrite(args.out, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print("wrote", args.out, sheet.shape)


if __name__ == "__main__":
    main()
