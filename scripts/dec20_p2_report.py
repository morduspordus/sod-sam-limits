"""Dec 20 CVIU reviews: the Table 6 / S21 / S22 oracle quantities with SAM's masks of the box + logit prompt (P2).

Reads the review2.py records of the paper's prompt (results/review2/<sod>_<ds>.pkl) and of P2 (results/review2/logit_box/,
written by jobs/dec18_box/review2.sbatch with --prompt mask_zoom_logit_box), and computes for each exactly as
review2.report():
  loss share and oracle recovery by distance band (<= 3, (3, 10], > 10 px), the band oracle's recovery,
  the oracle's recovery of all the loss, and per SOD error type the loss share, the recovery and the share of images on
  which one of SAM's three masks matches the ground truth (IoU >= .85).
The paper's prompt must reproduce results/review2/report_<sod>.json (asserted, 1e-12), which checks this code; P2 then
uses the same code on the other records. Nothing is written over the paper's files.

  python -I scripts/dec20_p2_report.py
"""
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from sodsam import data

ROOT = Path(__file__).resolve().parents[1]
R2 = ROOT / "results" / "review2"
GROUPS = {"boundary": ("boundary",), "part/whole": ("part_of_gt", "whole_of_gt"), "extent": ("under_extent", "over_extent"),
          "other object": ("other_object",), "mixed": ("mixed",)}


def summary(path):
    recs = pickle.load(open(path, "rb"))["records"]
    ne = [r for r in recs if not r["gt_empty"]]
    orc = [r["oracle"] for r in ne]
    n_all = len(recs)
    gain = np.sum([o["gain_band"] for o in orc], 0) / n_all
    loss = np.sum([o["loss_band"] for o in orc], 0) / n_all
    bo = np.sum([o["band_oracle"] for o in orc], 0) / n_all
    L = sum(1 - o["f_sod"] for o in orc) + (len(recs) - len(ne))
    Gt = sum(o["f_orc"] - o["f_sod"] for o in orc)
    by = {}
    for g, cats in GROUPS.items():
        sel = [o for r, o in zip(ne, orc) if r["cat"] in cats]
        lg = sum(1 - o["f_sod"] for o in sel)
        gg = sum(o["f_orc"] - o["f_sod"] for o in sel)
        by[g] = {"n": len(sel), "loss_share": lg / L, "recovered": gg / max(lg, 1e-12),
                 "sam_iou85": float(np.mean([o["best_sam_iou_gt"] >= 0.85 for o in sel]))}
    return {"loss": loss.tolist(), "recovered": (gain / np.maximum(loss, 1e-12)).tolist(),
            "band_oracle_recovered": (bo / np.maximum(loss, 1e-12)).tolist(),
            "oracle_recovered_all": Gt / max(L, 1e-12), "by_type": by}


def main():
    out = {}
    for m in ("samba", "selfreformer"):
        ref = json.loads((R2 / f"report_{m}.json").read_text())
        for ds in data.EVAL_DATASETS:
            p = summary(R2 / f"{m}_{ds}.pkl")
            r = ref[ds]
            assert np.allclose(p["recovered"], r["oracle_band"]["recovered"], atol=1e-12, rtol=0), (m, ds)
            assert np.allclose(p["band_oracle_recovered"], r["oracle_band"]["band_oracle_recovered"], atol=1e-12, rtol=0)
            assert abs(p["oracle_recovered_all"] - r["oracle_recovered_all"]) < 1e-12, (m, ds)
            for g, v in p["by_type"].items():
                assert abs(v["sam_iou85"] - r["oracle_by_type"][g]["sam_iou85"]) < 1e-12, (m, ds, g)
                assert abs(v["recovered"] - r["oracle_by_type"][g]["recovered"]) < 1e-12, (m, ds, g)
            q = summary(R2 / "logit_box" / f"{m}_{ds}.pkl")
            out.setdefault(m, {})[ds] = {"paper": p, "p2": q}

            def far(s):        # bands are <=3, (3,5], (5,10], >10: report <=3 and >10
                return s["recovered"][0], s["recovered"][3], s["band_oracle_recovered"][0]
            print(f"{m:12s} {ds:9s} recovered all {p['oracle_recovered_all']:.0%} -> {q['oracle_recovered_all']:.0%} | "
                  "<=3px rec {:.0%} -> {:.0%}, band oracle {:.0%} -> {:.0%} | >10px rec {:.0%} -> {:.0%}".format(
                      far(p)[0], far(q)[0], far(p)[2], far(q)[2], far(p)[1], far(q)[1]))
            print(f"{'':22s} SAM mask IoU>=.85: " + "; ".join(
                f"{g} {p['by_type'][g]['sam_iou85']:.0%} -> {q['by_type'][g]['sam_iou85']:.0%}" for g in GROUPS))
    (ROOT / "results" / "dec20_p2").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "dec20_p2" / "report_p2.json").write_text(json.dumps(out, indent=1))
    print("paper's prompt reproduces report_<sod>.json for both SOD models; wrote results/dec20_p2/report_p2.json")


if __name__ == "__main__":
    main()
