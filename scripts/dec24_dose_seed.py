"""Dec 24 (review dec24e M5): before SAM runs on a dose-response level samba_{obj,col}_fNNN, link SAM's mask_zoom
masks of Samba's released maps for the images the degradation left clean (their sod png is a hard link of Samba's,
same inode), and write their scores to the level's scores.json, so that run_sam.py (which skips ids in scores.json)
runs SAM only on the corrupted images. SAM's outputs depend only on the image and the map, so the linked masks are
what SAM would give for these images.

  python -I scripts/dec24_dose_seed.py --tag samba_obj_f050 --datasets MSOD ...
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sodsam import data

P = "sam_mask_zoom"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    args = ap.parse_args()
    for ds in args.datasets:
        src_sod, dst_sod = data.run_dir("samba", ds, "sod"), data.run_dir(args.tag, ds, "sod")
        src, dst = data.run_dir("samba", ds, P), data.run_dir(args.tag, ds, P)
        assert not dst.exists(), dst
        dst.mkdir(parents=True)
        sc = json.loads((src / "scores.json").read_text())
        ids = data.list_ids(ds)
        out, n_clean = {}, 0
        for i in ids:
            if os.stat(src_sod / f"{i}.png").st_ino != os.stat(dst_sod / f"{i}.png").st_ino:
                continue
            n_clean += 1
            for k in (1, 2, 3):
                os.link(src / f"{i}_{k}.png", dst / f"{i}_{k}.png")
            out[i] = sc[i]
        (dst / "scores.json").write_text(json.dumps(out))
        print(args.tag, ds, "ids", len(ids), "clean (linked)", n_clean, "to run", len(ids) - n_clean, flush=True)


if __name__ == "__main__":
    main()
