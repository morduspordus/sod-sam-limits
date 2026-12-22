"""Dec 22: run scripts/finetune_sam_decoder.py with DUTS-TR restricted to the ids in --ids-file (the odd half of
DUTS-TR, results/dec22_degrade/odd_ids.txt), without editing that script (queued jobs import it). Only the listing
of the training dataset changes. Validation and test datasets are listed as usual.

  python -I scripts/dec22_ft_ids.py --ids-file results/dec22_degrade/odd_ids.txt -- <finetune_sam_decoder args>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parent))

from sodsam import data

argv = sys.argv[1:]
assert argv[0] == "--ids-file" and argv[2] == "--", argv
ids_keep = [l.strip() for l in Path(argv[1]).read_text().splitlines() if l.strip()]
rest = argv[3:]
assert rest[rest.index("--train-dataset") + 1] == "DUTS-TR", rest
_orig = data.list_ids


def list_ids(name):
    ids = _orig(name)
    if name != "DUTS-TR":
        return ids
    keep = set(ids_keep)
    out = [i for i in ids if i in keep]
    assert len(out) == len(keep), (len(out), len(keep))
    return out


data.list_ids = list_ids
import finetune_sam_decoder as F  # noqa: E402  (imports sodsam.data, now patched)

assert F.data.list_ids is list_ids
print(f"dec22_ft_ids: DUTS-TR restricted to {len(ids_keep)} ids from {argv[1]}", flush=True)
sys.argv = ["finetune_sam_decoder.py"] + rest
F.main()
