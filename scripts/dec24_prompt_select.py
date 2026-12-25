"""Dec 24 (reviews dec24f): the prompt chosen on the tuning images, not on the benchmarks.

Declared grid: the SAM 2.1 prompts for which the vote was tuned with the paper's full search (linear unary, paper
pairwise, binary output, MSOD + MSRA-B1K + MSRA-B4K) and the head trained with the paper's recipe:
  vote  plain (mask_soft), zoom-in (mask_zoom, the paper's), zoom-in + box of the 0..255 encoding (mask_zoom_box),
        zoom-in logit + box (mask_zoom_logit_box, "the box prompt")
  head  plain (<m>_hsoft_s0..2), zoom-in (<m>_hz, _s1, _s2), box prompt (<m>_hzp2_s0..2)
The vote's choice is the prompt with the highest F^max on all 5167 tuning images (the search's own objective); the
head's, the highest mean over its runs of the best validation F (MSOD + MSRA-B1K, the epoch selection). Reported:
the choice, and for the head the benchmark F^max of every prompt (mean of the runs' test F^max) with the gain of
the chosen prompt over the paper's (the votes' benchmark F^max are in the paper's tables). Nothing here looks at the benchmarks to choose.

  python -I scripts/dec24_prompt_select.py --extra <dir with the cluster-only jsons>
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
VOTE = {"plain": "mask_soft", "zoom": "mask_zoom", "zoom+box": "mask_zoom_box", "logit+box": "mask_zoom_logit_box"}
HEAD = {"plain": ["{m}_hsoft_s0", "{m}_hsoft_s1", "{m}_hsoft_s2"], "zoom": ["{m}_hz", "{m}_hz_s1", "{m}_hz_s2"],
        "logit+box": ["{m}_hzp2_s0", "{m}_hzp2_s1", "{m}_hzp2_s2"]}


def find(name, dirs):
    for d in dirs:
        p = d / name
        if p.exists():
            return json.loads(p.read_text())
    raise FileNotFoundError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", required=True)
    args = ap.parse_args()
    extra = Path(args.extra)
    out = {}
    for m in ("samba", "selfreformer"):
        rec = {"vote": {}, "head": {}}
        for k, p in VOTE.items():
            d = find(f"{m}_MSOD+MSRA-B1K+MSRA-B4K_{p}_linear_paper_binary_all.json", [ROOT / "results" / "tune2", extra])
            a = d["args"]
            assert (a["n_random"], a["rounds"], a["n_refine"], a["seed"]) == (300, 2, 80, 0), (m, k, a)
            assert a.get("tune_half", "all") == "all" and d["tune"]["n"] == 5167, (m, k)
            rec["vote"][k] = {"tune_F": d["tune"]["Fmax"]}
        for k, tags in HEAD.items():
            ds = []
            for t in tags:
                try:
                    ds.append(find(f"{t.format(m=m)}.json", [ROOT / "results" / "heads", ROOT / "results" / "head", extra]))
                except FileNotFoundError:
                    print("   (missing run", t.format(m=m), ")")
            assert len(ds) >= 2, (m, k, len(ds))
            for d in ds:
                assert d["args"]["train_dataset"] in ("MSRA-B4K", ["MSRA-B4K"]), (m, k, d["args"]["train_dataset"])
                assert list(d["args"]["val_datasets"]) == ["MSOD", "MSRA-B1K"], (m, k)
            rec["head"][k] = {"val_F": sum(d["best_val_F"] for d in ds) / len(ds), "val_F_runs": [d["best_val_F"] for d in ds], "n_runs": len(ds),
                              "bench": {b: sum(d["test"][b]["Fmax"] for d in ds) / len(ds) for b in BENCH}}
        for probe, key in (("vote", "tune_F"), ("head", "val_F")):
            ch = max(rec[probe], key=lambda k: rec[probe][k][key])
            rec[probe + "_choice"] = ch
        ch = rec["head_choice"]
        rec["head_gain_over_zoom"] = {b: rec["head"][ch]["bench"][b] - rec["head"]["zoom"]["bench"][b] for b in BENCH}
        out[m] = rec
        for probe, key in (("vote", "tune_F"), ("head", "val_F")):
            print(m, probe, "choice:", rec[probe + "_choice"])
            for k, v in rec[probe].items():
                print(f"   {k:10s} {key} {v[key]:.4f}" + ("  bench " + " ".join(f"{v['bench'][b]:.4f}" for b in BENCH) if "bench" in v else ""))
        print("   head chosen - zoom:", " ".join(f"{rec['head_gain_over_zoom'][b]:+.4f}" for b in BENCH))
    od = ROOT / "results" / "dec24_prompt_select"
    od.mkdir(parents=True, exist_ok=True)
    (od / "prompt_select.json").write_text(json.dumps(out, indent=1))
    print("wrote", od / "prompt_select.json")


if __name__ == "__main__":
    main()
