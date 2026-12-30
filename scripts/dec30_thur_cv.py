"""Dec 30 (CVIU review dec30a: r06, r09, r10): does the room found on DUTS-TR reflect the DUTS group's labeling rather
than refinement? A cross-source test on THUR15K (6233 images of five keyword categories, Cheng et al., a group unrelated
to DUTS; the released Samba never saw it, so its THUR15K maps are honest test maps and need no out-of-fold scheme).

Registers THUR15K (scripts/dec24_thur_run.py) and its two fixed random halves as subsets, without editing
sodsam/data.py:
  THUR15K-A   3117 images, np.random.default_rng(30).choice(ids, 3117) (the subset rule of data.list_ids)
  THUR15K-B   the other 3116
and runs a pipeline script with them registered, as dec24_thur_run.py does:
  python scripts/dec30_thur_cv.py check
  python scripts/dec30_thur_cv.py scripts/finetune_sam_decoder.py --sod-model samba --train-dataset THUR15K-A ...
The Samba maps of a half are those of THUR15K: OUT_ROOT/<sod>/THUR15K-A and -B are symlinks to OUT_ROOT/<sod>/THUR15K
(made by `check --link samba`), so the halves read exactly the maps of the full set.

`check` asserts: the two halves are disjoint, their union is the 6233 ids of THUR15K, the sizes are 3117 / 3116, the
split is the same in two calls, every id of a half has a Samba map and a GT of the same shape (first and last ten).
"""
import os
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sodsam import data  # noqa: E402
import dec24_thur_run  # noqa: E402

NAME = "THUR15K"
HALVES = {"THUR15K-A": 3117, "THUR15K-B": -3117}
SEED = 30


def register():
    dec24_thur_run.register()
    for h, size in HALVES.items():
        data.DATASETS[h] = data.DATASETS[NAME]
        data.SUBSETS[h] = (NAME, size, SEED)


def link(sod):
    src = data.OUT_ROOT / sod / NAME
    assert (src / "sod").is_dir(), src
    for h in HALVES:
        dst = data.OUT_ROOT / sod / h
        if dst.is_symlink() or dst.exists():
            assert os.path.realpath(dst) == os.path.realpath(src), (dst, os.path.realpath(dst), src)
        else:
            os.symlink(src, dst)
            print(f"linked {dst} -> {src}", flush=True)


def check(sod):
    full = data.list_ids(NAME)
    assert len(full) == dec24_thur_run.N, len(full)
    a, b = data.list_ids("THUR15K-A"), data.list_ids("THUR15K-B")
    assert (len(a), len(b)) == (3117, 3116), (len(a), len(b))
    assert not set(a) & set(b) and sorted(set(a) | set(b)) == full
    assert a == data.list_ids("THUR15K-A") and b == data.list_ids("THUR15K-B")
    for h, ids in (("THUR15K-A", a), ("THUR15K-B", b)):
        for i in ids[:10] + ids[-10:]:
            s = data.read_png(data.run_dir(sod, h, "sod") / f"{i}.png")
            g = data.load_gt(h, i)
            assert s.shape == g.shape, (h, i, s.shape, g.shape)
        cats = sorted({i.split("_")[0] for i in ids})
        print(f"{h}: {len(ids)} ids, categories {cats}, first {ids[:3]}", flush=True)
    print("THURCV_CHECK_OK", flush=True)


if __name__ == "__main__":
    register()
    if sys.argv[1] == "check":
        sod = sys.argv[3] if len(sys.argv) > 3 and sys.argv[2] == "--link" else "samba"
        if len(sys.argv) > 3 and sys.argv[2] == "--link":
            link(sod)
        check(sod)
    else:
        target = sys.argv[1]
        sys.argv = sys.argv[1:]
        runpy.run_path(target, run_name="__main__")
