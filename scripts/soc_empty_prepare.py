"""SOC validation images WITHOUT a salient object (Dec 10 reviews, TPAMI minor 21), and a 40-image check set.

soc_prepare.py kept the 600 SOC-Val images whose mask is non-empty (mask > 128 anywhere). This writes the
complement under the same rule:
  <SALIENCY_DATA>/SOC-Empty/images/<id>.jpg   symlinks to the released images whose mask is empty
  <SALIENCY_DATA>/SOC-Empty/masks/<id>.png    all-zero masks (0/255 uint8, image size)
and a check set of the first 40 SOC-Val ids, run through the whole pipeline again to verify it reproduces the
stored SOC-Val maps:
  <SALIENCY_DATA>/SOC-ValChk/{images,masks}   symlinks to SOC-Val's
plus Samba's lists <samba-root>/rgb_dataset/<name>/test.txt. The datasets are registered at run time by
scripts/socempty_run.py (sodsam/data.py is not edited while other jobs import it).

  python -I scripts/soc_empty_prepare.py --src ~/sodsam/data/downloads/soc/SOC6K_Release/ValSet --samba-root ~/samba/Samba
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image

from sodsam import data

EXTRA = {"SOC-Empty": ("SOC-Empty/images", "SOC-Empty/masks"), "SOC-ValChk": ("SOC-ValChk/images", "SOC-ValChk/masks")}
N_CHECK = 40


def register():
    data.DATASETS.update(EXTRA)


def link(src, dst):
    if not dst.exists():
        os.symlink(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--samba-root", required=True)
    args = ap.parse_args()
    register()
    src = Path(args.src).expanduser()
    img_dir, gt_dir = src / "Imgs", src / "gt"
    gts = {p.stem: p for p in gt_dir.iterdir() if p.suffix.lower() == ".png"}
    out = data.DATA_ROOT / "SOC-Empty"
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    all_ids, empty = [], []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() not in (".jpg", ".png"):
            continue
        assert p.suffix.lower() == ".jpg", p           # all SOC images are .jpg (soc_prepare copies others)
        g = gts.get(p.stem)
        if g is None:
            continue
        all_ids.append(p.stem)
        m = np.array(Image.open(g))
        if m.ndim == 3:
            m = m[..., 0]
        if (m > 128).any():                            # the rule of soc_prepare.py
            continue
        empty.append(p.stem)
        link(p, out / "images" / (p.stem + ".jpg"))
        Image.fromarray(np.zeros(m.shape[:2], np.uint8)).save(out / "masks" / (p.stem + ".png"))
    val = data.list_ids("SOC-Val")
    assert data.list_ids("SOC-Empty") == sorted(empty)
    assert not set(val) & set(empty) and sorted(set(val) | set(empty)) == sorted(all_ids), "not the complement"
    for i in empty[:5]:                                # the masks match the images in size
        assert data.load_gt("SOC-Empty", i).shape == data.load_image("SOC-Empty", i).shape[:2]
    chk = data.DATA_ROOT / "SOC-ValChk"
    (chk / "images").mkdir(parents=True, exist_ok=True)
    (chk / "masks").mkdir(parents=True, exist_ok=True)
    for i in val[:N_CHECK]:
        link(data.image_dir("SOC-Val") / f"{i}.jpg", chk / "images" / f"{i}.jpg")
        link(data.mask_dir("SOC-Val") / f"{i}.png", chk / "masks" / f"{i}.png")
    assert data.list_ids("SOC-ValChk") == val[:N_CHECK]
    for name, ids in (("SOC-Empty", sorted(empty)), ("SOC-ValChk", val[:N_CHECK])):
        d = Path(args.samba_root).expanduser() / "rgb_dataset" / name
        d.mkdir(parents=True, exist_ok=True)
        for sub in ("images", "masks"):
            link(data.DATA_ROOT / name / sub, d / sub)
        (d / "test.txt").write_text("".join(f"/images/{i}.jpg /masks/{i}.png\n" for i in ids))
    print(f"SOC-Val: {len(all_ids)} images with a mask, {len(val)} salient, {len(empty)} empty (complement OK), "
          f"check set {N_CHECK}", flush=True)


if __name__ == "__main__":
    main()
