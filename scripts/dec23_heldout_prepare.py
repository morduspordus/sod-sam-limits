"""Dec 23 (review i, major 2): held-out benchmarks that no design choice saw, HRSOD-TE-1k (400) and UHRSD-TE-1k (988),
plus a check set DUTS-TE-Chk40 (the first 40 DUTS-TE ids) that the held-out pipeline must reproduce against the stored
DUTS-TE outputs.

  register()   adds DUTS-TE-Chk40 to sodsam.data.DATASETS (sodsam/data.py is not edited; scripts run through
               scripts/dec23_heldout_run.py, worker processes are forked and inherit it)
  main         makes <SALIENCY_DATA>/DUTS-TE-Chk40/{images,masks} (symlinks to DUTS-TE's), Samba's lists
               <samba-root>/rgb_dataset/<name>/test.txt for the three sets (DUTS-TE-Chk40: the first 40 lines of
               Samba's own DUTS-TE list, checked against the ids), and with --link-oof the links
               output/samba_oof/<ds> -> output/samba/<ds> (as for the benchmarks: samba_oof's test maps are Samba's)

  python -I scripts/dec23_heldout_prepare.py --samba-root ~/samba/Samba
  python -I scripts/dec23_heldout_prepare.py --samba-root ~/samba/Samba --link-oof
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sodsam import data

CHK = "DUTS-TE-Chk40"
N_CHK = 40
HELDOUT = ["HRSOD-TE-1k", "UHRSD-TE-1k"]
SETS = HELDOUT + [CHK]


def register():
    data.DATASETS[CHK] = (f"{CHK}/images", f"{CHK}/masks")


def link(src, dst):
    if dst.is_symlink() or dst.exists():
        assert os.path.realpath(dst) == os.path.realpath(src), (dst, os.path.realpath(dst), src)
        return
    os.symlink(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samba-root", required=True)
    ap.add_argument("--link-oof", action="store_true")
    args = ap.parse_args()
    register()
    ids = data.list_ids("DUTS-TE")[:N_CHK]
    root = data.DATA_ROOT / CHK
    for sub, d in (("images", data.image_dir("DUTS-TE")), ("masks", data.mask_dir("DUTS-TE"))):
        (root / sub).mkdir(parents=True, exist_ok=True)
        for i in ids:
            src = next(d.glob(f"{i}.*"))
            link(src, root / sub / src.name)
    assert data.list_ids(CHK) == ids, "check set ids differ from DUTS-TE's first 40"
    for i in ids[:3]:
        assert data.load_gt(CHK, i).shape == data.load_gt("DUTS-TE", i).shape
    rgb = Path(args.samba_root).expanduser() / "rgb_dataset"
    lines = (rgb / "DUTS-TE" / "test.txt").read_text().splitlines()
    chk_lines = [l for l in lines if l.strip() and Path(l.split()[0]).stem in set(ids)]
    assert len(chk_lines) == N_CHK, len(chk_lines)
    for name in SETS:
        d = rgb / name
        d.mkdir(parents=True, exist_ok=True)
        if name == CHK:
            for sub in ("images", "masks"):          # Samba's DUTS-TE folders, so that the list lines resolve as there
                src = rgb / "DUTS-TE" / sub
                if src.exists():
                    link(src, d / sub)
            (d / "test.txt").write_text("\n".join(chk_lines) + "\n")
        else:
            for sub, src in (("images", data.image_dir(name)), ("masks", data.mask_dir(name))):
                link(src, d / sub)
            hid = data.list_ids(name)
            assert len(hid) in (400, 988), (name, len(hid))
            for i in hid[:3]:
                assert (data.image_dir(name) / f"{i}.jpg").exists() and (data.mask_dir(name) / f"{i}.png").exists(), i
            (d / "test.txt").write_text("".join(f"/images/{i}.jpg /masks/{i}.png\n" for i in hid))
        print(f"{name}: {len((d / 'test.txt').read_text().splitlines())} list lines", flush=True)
    if args.link_oof:
        for name in SETS:
            src, dst = data.OUT_ROOT / "samba" / name, data.OUT_ROOT / "samba_oof" / name
            assert src.is_dir(), src
            link(src, dst)
            print(f"linked {dst} -> {src}", flush=True)


if __name__ == "__main__":
    main()
