"""Dec 22: SAM's loose automatic masks (scripts/run_sam_extra.py --prompt auto_loose) on the images of DUTS-TR that
Samba's fold A predicts (its out-of-fold half, ~/samba/Samba/rgb_dataset/DUTS-TR-A/test.txt), shard --shard i of
--n-shards. Used by scripts/dec22_degrade_objlike.py to corrupt the out-of-fold maps with object-like errors.
Only the listing of DUTS-TR changes; run_sam_extra.py is not edited.

  python -I scripts/dec22_auto_ids.py --shard 0 --n-shards 3
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parent))

from sodsam import data

argv = sys.argv[1:]
assert argv[0] == "--shard" and argv[2] == "--n-shards", argv
shard, n_shards = int(argv[1]), int(argv[3])
assert 0 <= shard < n_shards
FOLD = Path(os.path.expanduser("~/samba/Samba/rgb_dataset/DUTS-TR-A"))
test_a = {Path(l.split()[0]).stem for l in (FOLD / "test.txt").read_text().splitlines() if l.strip()}
assert len(test_a) == 5276, len(test_a)
_orig = data.list_ids


def list_ids(name):
    ids = _orig(name)
    if name != "DUTS-TR":
        return ids
    keep = [i for i in ids if i in test_a]
    assert len(keep) > 5200, len(keep)
    return keep[shard::n_shards]


data.list_ids = list_ids
import run_sam_extra as R  # noqa: E402

assert R.data.list_ids is list_ids
print(f"dec22_auto_ids: DUTS-TR fold A predicted half, shard {shard}/{n_shards}: {len(list_ids('DUTS-TR'))} ids",
      flush=True)
sys.argv = ["run_sam_extra.py", "--prompt", "auto_loose", "--datasets", "DUTS-TR"]
R.main()
