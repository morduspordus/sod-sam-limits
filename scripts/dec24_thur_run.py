"""Dec 24 (review dec24e M3): run a pipeline script with THUR15K registered (an ordinary-resolution held-out benchmark,
Cheng et al.'s THUR15K: 6233 images with masks, ids <Category>_<number>), without editing sodsam/data.py:
  python scripts/dec24_thur_run.py scripts/run_sam.py --sod-model samba ... --datasets THUR15K
Also registers DUTS-TE-Chk40 when dec23_heldout_prepare is importable (code_dec23). Worker processes are forked
(Linux), so they inherit the registration.

  python scripts/dec24_thur_run.py prepare --samba-root ~/samba/Samba [--link-oof]
makes Samba's list <samba-root>/rgb_dataset/THUR15K/test.txt (with images/ and masks/ links) and, with --link-oof,
output/samba_oof/THUR15K -> output/samba/THUR15K (samba_oof's test maps are Samba's, as for the other test sets).
"""
import os
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sodsam import data  # noqa: E402

NAME = "THUR15K"
N = 6233


def register():
    data.DATASETS[NAME] = (f"{NAME}/images", f"{NAME}/masks")
    try:
        import dec23_heldout_prepare
        dec23_heldout_prepare.register()
    except ImportError:
        pass


def link(src, dst):
    if dst.is_symlink() or dst.exists():
        assert os.path.realpath(dst) == os.path.realpath(src), (dst, os.path.realpath(dst), src)
        return
    os.symlink(src, dst)


def prepare(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--samba-root", required=True)
    ap.add_argument("--link-oof", action="store_true")
    a = ap.parse_args(argv)
    ids = data.list_ids(NAME)
    assert len(ids) == N, len(ids)
    for i in ids[:5] + ids[-5:]:
        assert (data.image_dir(NAME) / f"{i}.jpg").exists() and (data.mask_dir(NAME) / f"{i}.png").exists(), i
        g = data.load_gt(NAME, i)
        assert g.any() and g.shape == data.load_image(NAME, i).shape[:2], i
    d = Path(a.samba_root).expanduser() / "rgb_dataset" / NAME
    d.mkdir(parents=True, exist_ok=True)
    for sub, src in (("images", data.image_dir(NAME)), ("masks", data.mask_dir(NAME))):
        link(src, d / sub)
    (d / "test.txt").write_text("".join(f"/images/{i}.jpg /masks/{i}.png\n" for i in ids))
    print(f"{NAME}: {len((d / 'test.txt').read_text().splitlines())} list lines", flush=True)
    if a.link_oof:
        src, dst = data.OUT_ROOT / "samba" / NAME, data.OUT_ROOT / "samba_oof" / NAME
        assert src.is_dir(), src
        link(src, dst)
        print(f"linked {dst} -> {src}", flush=True)


if __name__ == "__main__":
    register()
    if sys.argv[1] == "prepare":
        prepare(sys.argv[2:])
    else:
        target = sys.argv[1]
        sys.argv = sys.argv[1:]
        runpy.run_path(target, run_name="__main__")
