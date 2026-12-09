"""Fusion head trained on DUTS-TR over three seeds (seed 0: <sod>_hz_dutstr, seeds 1-2: <sod>_hz_dutstr_s1/_s2),
against the SOD map and the paper's head (MSRA-B4K, three seeds): Fmax per benchmark, mean and std over seeds,
and the validation F used for model selection.

  python -I scripts/dutstr_seeds_summary.py
"""
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1] / "results"
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
SOD = {"samba": [.931, .965, .862, .894, .952], "selfreformer": [.903, .943, .807, .879, .936]}


def load(tag):
    for d in ("heads", "head"):
        p = RES / d / f"{tag}.json"
        if p.exists():
            return json.loads(p.read_text())
    raise FileNotFoundError(tag)


out = {}
for m in ("samba", "selfreformer"):
    dut = [load(t) for t in (f"{m}_hz_dutstr", f"{m}_hz_dutstr_s1", f"{m}_hz_dutstr_s2")]
    msr = [load(t) for t in (f"{m}_hz", f"{m}_hz_s1", f"{m}_hz_s2")]
    D = np.array([[r["test"][b]["Fmax"] for b in BENCH] for r in dut])
    M = np.array([[r["test"][b]["Fmax"] for b in BENCH] for r in msr])
    out[m] = {"dutstr_mean": D.mean(0).tolist(), "dutstr_std": D.std(0, ddof=1).tolist(),
              "msra_mean": M.mean(0).tolist(), "sod": SOD[m],
              "val_dutstr": [r["best_val_F"] for r in dut], "val_msra": [r["best_val_F"] for r in msr]}
    print(m)
    print("  DUTS-TR seeds:", np.round(D, 4).tolist())
    print("  DUTS-TR mean  ", np.round(D.mean(0), 4), "std", np.round(D.std(0, ddof=1), 4))
    print("  MSRA-B4K mean ", np.round(M.mean(0), 4))
    print("  DUTS-TR - SOD ", np.round(D.mean(0) - SOD[m], 4))
    print("  DUTS-TR - MSRA", np.round(D.mean(0) - M.mean(0), 4))
    print("  val F DUTS-TR", np.round(out[m]["val_dutstr"], 4), "MSRA", np.round(out[m]["val_msra"], 4))
(RES / "heads" / "dutstr_seeds_summary.json").write_text(json.dumps(out, indent=1))
