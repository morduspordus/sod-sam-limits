"""Run a pipeline script with DUTS-TE-Chk40 registered (dec23_heldout_prepare.py), without editing sodsam/data.py:
  python scripts/dec23_heldout_run.py scripts/run_sam.py --sod-model samba ... --datasets DUTS-TE-Chk40
Worker processes are forked (Linux), so they inherit the registration."""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dec23_heldout_prepare  # noqa: E402

dec23_heldout_prepare.register()
target = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(target, run_name="__main__")
