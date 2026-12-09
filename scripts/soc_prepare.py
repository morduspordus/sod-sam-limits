"""Prepare SOC (Fan et al., ECCV 2018) for the frozen-protocol test (Dec 9 reviews, TPAMI W2).

The public release has masks only for its training and validation sets, so we use the validation set (1200
images). As is usual for SOC's salient-object evaluation, only images with a non-empty mask are kept (the others
are SOC's non-salient images). Writes
  <SALIENCY_DATA>/<name>/images/<id>.jpg   symlinks to the released images
  <SALIENCY_DATA>/<name>/masks/<id>.png    the masks (0/255), non-empty ones only
and, with --samba-root, Samba's list <samba-root>/rgb_dataset/<name>/test.txt with images/masks symlinks.

  python -I scripts/soc_prepare.py --src ~/sodsam/data/downloads/soc/SOC6K_Release/ValSet --name SOC-Val \
      --samba-root ~/samba/Samba
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image

from sodsam import data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="the released split folder (with Imgs/ and gt/)")
    ap.add_argument("--name", default="SOC-Val")
    ap.add_argument("--samba-root", default=None)
    args = ap.parse_args()
    src = Path(args.src).expanduser()
    img_dir, gt_dir = src / "Imgs", src / "gt"
    assert img_dir.is_dir() and gt_dir.is_dir(), (img_dir, gt_dir)
    out = data.DATA_ROOT / args.name
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    gts = {p.stem: p for p in gt_dir.iterdir() if p.suffix.lower() == ".png"}
    n_img = n_empty = n_kept = n_nogt = 0
    ids = []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() not in (".jpg", ".png"):
            continue
        n_img += 1
        g = gts.get(p.stem)
        if g is None:
            n_nogt += 1
            continue
        m = np.array(Image.open(g))
        if m.ndim == 3:
            m = m[..., 0]
        m = m > 128
        if not m.any():
            n_empty += 1
            continue
        link = out / "images" / (p.stem + ".jpg")
        if not link.exists():
            if p.suffix.lower() == ".jpg":
                try:
                    os.symlink(p, link)
                except OSError:            # no symlink privilege (Windows): copy
                    shutil.copy2(p, link)
            else:
                Image.open(p).convert("RGB").save(link, quality=95)
        Image.fromarray(m.astype(np.uint8) * 255).save(out / "masks" / (p.stem + ".png"))
        ids.append(p.stem)
        n_kept += 1
    print(f"{args.name}: {n_img} images, {n_nogt} without a mask, {n_empty} with an empty mask (non-salient), "
          f"{n_kept} kept", flush=True)
    data.DATASETS[args.name] = (f"{args.name}/images", f"{args.name}/masks")
    assert data.list_ids(args.name) == sorted(ids), "data.py must register the dataset as <name>/images, <name>/masks"
    if args.samba_root:
        d = Path(args.samba_root).expanduser() / "rgb_dataset" / args.name
        d.mkdir(parents=True, exist_ok=True)
        for sub in ("images", "masks"):
            link = d / sub
            if not link.exists():
                os.symlink(out / sub, link)
        (d / "test.txt").write_text("".join(f"/images/{i}.jpg /masks/{i}.png\n" for i in sorted(ids)))
        print(f"Samba list {d / 'test.txt'}: {len(ids)} lines", flush=True)


if __name__ == "__main__":
    main()
