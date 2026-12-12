"""E_s of the vote with empty maps scored as empty (all background) instead of PySODMetrics' whole image
(IJCV minor 14). With a non-empty ground truth both constant maps get the same enhanced-alignment score.

  python -I scripts/es_empty_check.py
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sodsam import data, metrics

def e_fixed(fm, gt):
    g = gt.astype(np.float64)
    if g.sum() == 0:
        enh = 1.0 - fm
    elif (1 - g).sum() == 0:
        enh = fm
    else:
        af, ag = fm - fm.mean(), g - g.mean()
        enh = (2 * ag * af / (ag * ag + af * af + metrics.EPS) + 1) ** 2 / 4
    return enh.sum() / (gt.size - 1 + metrics.EPS)

for sod in ("samba", "selfreformer"):
    d = json.load(open(f"results/eval_{sod}_zoom_5300.json"))["datasets"]
    for ds in data.EVAL_DATASETS:
        k = [x for x in d[ds] if x.startswith("v2:")][0]
        ref = d[ds][k]["E"]; refsod = d[ds]["sod"]["E"]
        E, E2, n0 = [], [], 0
        for i in data.list_ids(ds):
            m = data.read_png(data.run_dir(sod, ds, "gc_zoom") / f"{i}.png"); g = data.load_gt(ds, i)
            if m.shape != g.shape:
                raise SystemExit(f"shape {sod} {ds} {i}")
            e = metrics.e_measure(m, g); E.append(e)
            if m.max() == 0:
                n0 += 1
                E2.append(e_fixed(np.zeros(m.shape), g))
            else:
                E2.append(e)
        print(f"{sod:12s} {ds:9s} json E {ref:.4f} recomputed {np.mean(E):.4f} empty {n0:3d} empty-as-empty {np.mean(E2):.4f} SOD E {refsod:.4f}", flush=True)
