"""Run a pipeline script with the datasets SOC-Empty and SOC-ValChk registered (soc_empty_prepare.py), without
editing sodsam/data.py: python scripts/socempty_run.py scripts/run_sam.py --sod-model samba ... --datasets SOC-Empty
Worker processes are forked (Linux), so they inherit the registration."""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import soc_empty_prepare  # noqa: E402

soc_empty_prepare.register()
target = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(target, run_name="__main__")
