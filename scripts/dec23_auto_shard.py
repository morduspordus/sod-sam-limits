"""Dec 23: SAM's loose automatic masks (scripts/run_sam_extra.py --prompt auto_loose) on shard --shard i of --n-shards
of one dataset. Used by scripts/dec23_degrade_samba.py (object-like errors in Samba's maps of the tuning sets and
benchmarks). Only the listing of that dataset changes; run_sam_extra.py is not edited, and existing .npz are kept.

  python -I scripts/dec23_auto_shard.py --dataset MSRA-B4K --shard 0 --n-shards 2
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parent))

from sodsam import data

argv = sys.argv[1:]
assert argv[0] == "--dataset" and argv[2] == "--shard" and argv[4] == "--n-shards" and len(argv) == 6, argv
DS, shard, n_shards = argv[1], int(argv[3]), int(argv[5])
assert 0 <= shard < n_shards
_orig = data.list_ids


def list_ids(name):
    ids = _orig(name)
    return ids[shard::n_shards] if name == DS else ids


data.list_ids = list_ids
import run_sam_extra as R  # noqa: E402

assert R.data.list_ids is list_ids
print(f"dec23_auto_shard: {DS} shard {shard}/{n_shards}: {len(list_ids(DS))} of {len(_orig(DS))} ids", flush=True)
sys.argv = ["run_sam_extra.py", "--prompt", "auto_loose", "--datasets", DS]
R.main()
