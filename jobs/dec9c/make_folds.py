"""Two halves of DUTS-TR for Samba's out-of-fold training (run in ~/samba/Samba/rgb_dataset).
DUTS-TR-A trains on the even positions of the sorted image list and lists the odd ones as its test set
(the images it predicts); DUTS-TR-B the reverse. images/ and masks/ are symlinks to DUTS-TR's."""
import os
from pathlib import Path

root = Path(".")
lines = sorted(l for l in (root / "DUTS-TR" / "test.txt").read_text().splitlines() if l.strip())
assert len(lines) == 10553, len(lines)
halves = {"A": lines[0::2], "B": lines[1::2]}
for fold, other in (("A", "B"), ("B", "A")):
    d = root / f"DUTS-TR-{fold}"
    d.mkdir(exist_ok=True)
    for sub in ("images", "masks"):
        if not (d / sub).exists():
            os.symlink(os.path.abspath(root / "DUTS-TR" / sub), d / sub)
    (d / "train.txt").write_text("\n".join(halves[fold]) + "\n")
    (d / "test.txt").write_text("\n".join(halves[other]) + "\n")
    print(fold, len(halves[fold]), "train,", len(halves[other]), "predicted")
assert not set(halves["A"]) & set(halves["B"])
