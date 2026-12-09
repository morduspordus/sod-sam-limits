"""The MSRA-B / MSRA10K two-lab comparison as a function of the "same object" filter (round-4 reviews).

From the per-image records of two_lab_msra.py (results/two_lab_msra.json, reference MSRA-B, and
results/two_lab_msra_rev.json, reference MSRA10K): for each minimum IoU between the two labs' masks (none, .75, .80,
.85, .90, .95), the number of images and the paired difference SOD map at 1/2 minus the other lab's mask, in trimap
IoU and boundary F, with 95% bootstrap intervals over images (2000 resamples, rng 0). Writes
results/twolab_filter.json.

  python -I scripts/twolab_filter.py
"""
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1] / "results"
FILTERS = (None, 0.75, 0.80, 0.85, 0.90, 0.95)


def main():
    rng = np.random.default_rng(0)
    out = {}
    for name, ref in (("two_lab_msra.json", "MSRA-B"), ("two_lab_msra_rev.json", "MSRA10K")):
        d = json.loads((RES / name).read_text())
        assert d["reference"] == ref
        recs = d["records"]
        out[ref] = {}
        for f in FILTERS:
            sel = [r for r in recs if f is None or r["lab"]["iou"] >= f]
            row = {"n": len(sel), "other_lab": {m: float(np.mean([r["lab"][m] for r in sel])) for m in ("tiou5", "bf")}}
            for model in ("samba", "selfreformer"):
                for m in ("tiou5", "bf"):
                    dif = np.array([r[model][m] - r["lab"][m] for r in sel])
                    boot = dif[rng.integers(0, len(dif), size=(2000, len(dif)))].mean(1)
                    row[f"{model} {m}"] = {"mean": float(dif.mean()), "ci": [float(np.percentile(boot, 2.5)),
                                                                          float(np.percentile(boot, 97.5))]}
            key = "all" if f is None else f"{f:.2f}"
            out[ref][key] = row
            print(f"{ref:8s} IoU>={key:4s} n={row['n']:5d} "
                  + " ".join(f"{model[:6]} {m} {row[f'{model} {m}']['mean']:+.3f} "
                             f"[{row[f'{model} {m}']['ci'][0]:+.3f},{row[f'{model} {m}']['ci'][1]:+.3f}]"
                             for model in ("samba", "selfreformer") for m in ("tiou5", "bf")), flush=True)
    (RES / "twolab_filter.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
