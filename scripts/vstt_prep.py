"""Dec 27 (reviews dec27 r3 M2): training sets for VST++-T (official RGB_VST code, Swin-T) on Samba's two halves of
DUTS-TR and on all of DUTS-TR, so that a second SOD architecture has out-of-fold maps of DUTS-TR exactly like Samba's.

The halves are Samba's (~/samba/make_folds.py): DUTS-TR-A trains on the even positions of the sorted list and predicts
the odd ones, DUTS-TR-B the reverse. For each set (A, B, full) this writes ~/sodc/vstt/data/<set>/ in the layout of
RGB_VST/dataset.py (DUTS-TR-Image/<id>.jpg, DUTS-TR-Mask/<id>.png, DUTS-TR-Contour/<id>.png, all symlinks) and the
lists of the images each half predicts (A_predict.txt, B_predict.txt). VST's contour labels are not in the code release,
so they are made here as the morphological gradient (3 x 3 ellipse) of the mask thresholded at 127, about 2 px wide.
Existing files are never overwritten (a contour that exists is checked, not rewritten).

  python -I scripts/vstt_prep.py      (CPU; cv2 and numpy)
"""
import os
from pathlib import Path

import cv2
import numpy as np

RGB = Path.home() / "samba" / "Samba" / "rgb_dataset"
OUT = Path.home() / "sodc" / "vstt" / "data"


def ids_of(txt):
    out = []
    for line in Path(txt).read_text().splitlines():
        if not line.strip():
            continue
        img, msk = line.split()
        a, b = Path(img).stem, Path(msk).stem
        assert a == b and img.startswith("/images/") and msk.startswith("/masks/"), line
        out.append(a)
    assert len(out) == len(set(out)), txt
    return out


def contour(mask_path):
    m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    assert m is not None, mask_path
    b = (m > 127).astype(np.uint8) * 255
    return cv2.morphologyEx(b, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))


def main():
    full = ids_of(RGB / "DUTS-TR" / "test.txt")
    A, B = ids_of(RGB / "DUTS-TR-A" / "train.txt"), ids_of(RGB / "DUTS-TR-B" / "train.txt")
    pa, pb = ids_of(RGB / "DUTS-TR-A" / "test.txt"), ids_of(RGB / "DUTS-TR-B" / "test.txt")
    assert len(full) == 10553 and set(A) | set(B) == set(full) and not set(A) & set(B), (len(full), len(A), len(B))
    assert set(pa) == set(B) and set(pb) == set(A), "each half predicts the other"
    srt = sorted(full)
    assert A == srt[0::2] and B == srt[1::2], "halves as make_folds.py"
    img_dir, msk_dir = RGB / "DUTS-TR" / "images", RGB / "DUTS-TR" / "masks"
    cdir = OUT / "contours"
    cdir.mkdir(parents=True, exist_ok=True)
    n_new = 0
    for i, id_ in enumerate(full):
        c = contour(msk_dir / f"{id_}.png")
        p = cdir / f"{id_}.png"
        if p.exists():
            old = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            assert old is not None and np.array_equal(old, c), f"contour differs: {p}"
        else:
            assert cv2.imwrite(str(p), c), p
            n_new += 1
        if i % 2000 == 0:
            print(i, id_, "fg px", int((c > 0).sum()), flush=True)
    print(f"contours: {n_new} written, {len(full) - n_new} checked", flush=True)
    for name, ids in (("A", A), ("B", B), ("full", full)):
        for sub, src, ext in (("DUTS-TR-Image", img_dir, ".jpg"), ("DUTS-TR-Mask", msk_dir, ".png"),
                              ("DUTS-TR-Contour", cdir, ".png")):
            d = OUT / name / sub
            d.mkdir(parents=True, exist_ok=True)
            for id_ in ids:
                s, t = src / f"{id_}{ext}", d / f"{id_}{ext}"
                assert s.exists(), s
                if t.is_symlink() or t.exists():
                    assert os.path.realpath(t) == os.path.realpath(s), t
                else:
                    os.symlink(s, t)
            n = len(os.listdir(d))
            assert n == len(ids), (name, sub, n, len(ids))
        print(f"set {name}: {len(ids)} images", flush=True)
    (OUT / "A_predict.txt").write_text("\n".join(pa) + "\n")
    (OUT / "B_predict.txt").write_text("\n".join(pb) + "\n")
    print("VSTT_PREP_DONE", flush=True)


if __name__ == "__main__":
    main()
