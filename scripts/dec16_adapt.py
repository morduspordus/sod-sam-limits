"""Dec 16 review: the two stronger adaptations of SAM 2.1 (Tables S-samft2 and S-sam-embed) trained on the out-of-fold
Samba maps of DUTS-TR, as the fine-tuned decoder of Table S-oof (jobs/dec16_adapt).

  check-f NEW REF DS [DS ...] [--tol T]   F^max of NEW's test sets equals REF's (results/samft or results/head JSON)
  check-boot NEW REF                      every F / MAE difference and interval of a bootstrap_ci.py JSON is equal
  summary --out DIR                       per-run F^max and gains, means over runs, plain-decoder comparison (local)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SETS = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS", "SOC-Val"]


def load(p):
    return json.loads(Path(p).read_text())


def check_f(args):
    new, ref = load(args.new)["test"], load(args.ref)["test"]
    bad = []
    for ds in args.datasets:
        d = new[ds]["Fmax"] - ref[ds]["Fmax"]
        print(f"{ds:10s} new F^max {new[ds]['Fmax']:.6f} stored {ref[ds]['Fmax']:.6f} diff {d:+.2e} "
              f"(n {new[ds]['n']} / {ref[ds]['n']})", flush=True)
        if abs(d) > args.tol or new[ds]["n"] != ref[ds]["n"]:
            bad.append(ds)
    if bad:
        sys.exit(f"CHECK_F FAILED {args.new}: {bad} (tol {args.tol})")
    print(f"CHECK_F OK {args.new}", flush=True)


def check_boot(args):
    new, ref = load(args.new), load(args.ref)
    assert set(new) == set(ref), (sorted(new), sorted(ref))
    worst = 0.0
    for k in ref:
        for f in ("F_diff", "MAE_diff"):
            worst = max(worst, abs(new[k][f] - ref[k][f]))
        for f in ("F_ci", "MAE_ci"):
            worst = max(worst, *(abs(a - b) for a, b in zip(new[k][f], ref[k][f])))
        assert new[k]["n"] == ref[k]["n"], k
        print(f"{k:16s} dF {new[k]['F_diff']:+.6f} [{new[k]['F_ci'][0]:+.6f}, {new[k]['F_ci'][1]:+.6f}]  stored "
              f"{ref[k]['F_diff']:+.6f} [{ref[k]['F_ci'][0]:+.6f}, {ref[k]['F_ci'][1]:+.6f}]", flush=True)
    if worst > 1e-12:
        sys.exit(f"CHECK_BOOT FAILED: largest difference {worst:.3e}")
    print(f"CHECK_BOOT OK (largest difference {worst:.1e})", flush=True)


def run_rows(res, boot):
    """{dataset: {"Fmax", "gain", "ci", "excl0"}} of one run (test JSON + its bootstrap against the Samba map)."""
    out = {}
    for ds in SETS:
        b = boot[f"x-sod/{ds}"]
        assert b["n"] == res["test"][ds]["n"], (ds, b["n"], res["test"][ds]["n"])
        out[ds] = {"Fmax": res["test"][ds]["Fmax"], "gain": b["F_diff"], "ci": b["F_ci"],
                   "excl0": bool(b["F_ci"][0] > 0 or b["F_ci"][1] < 0), "n": b["n"]}
    return out


def selected_epoch(res):
    """Selected epoch (best mean validation F^max; -1 = SAM / the untrained net never wins for the head) and the
    number of epochs run."""
    log = [e for e in res.get("log", []) if "val" in e]
    f = [float(np.mean([v["Fmax"] for v in e["val"].values()])) for e in log]
    if not f:
        return None, 0
    best = log[int(np.argmax(f))]["epoch"]          # first maximum, as the strict '>' of both trainers
    return best, sum(e["epoch"] >= 0 for e in log)


def method(runs, extra=None):
    per = {f"run{i + 1}": r for i, r in enumerate(runs)}
    mean = {ds: {"Fmax": float(np.mean([r[ds]["Fmax"] for r in runs])),
                 "gain": float(np.mean([r[ds]["gain"] for r in runs]))} for ds in SETS}
    return {"runs": per, "mean": mean, "n_runs": len(runs), **(extra or {})}


def summary(args):
    up = ROOT / "results" / "dec16_adapt"
    seeds = ROOT / "results" / "dec10" / "seeds"
    oof = ROOT / "results" / "dec9c" / "oof"
    out = {"protocol": "trained on the out-of-fold Samba maps of DUTS-TR (samba_oof), epoch selected on MSOD + "
                       "MSRA-B1K, applied to the released Samba's maps; gain = F^max - F^max of the Samba map, paired "
                       "bootstrap over images (2000 resamples, rng 0, bootstrap_ci.py)"}
    # the plain out-of-fold decoder of Table S-oof (seed 0 in dec9c/oof, seeds 1/2 in dec10/seeds)
    plain = [run_rows(load(oof / "samba_oof_samft.json"), load(oof / "oof_samba_oof_samft_boot.json"))]
    plain += [run_rows(load(seeds / f"samba_oof_samft_s{s}.json"), load(seeds / f"samba_oof_samft_s{s}_boot.json"))
              for s in (1, 2)]
    out["decoder_dtr_oof"] = method(plain, {"source": "Table S-oof (existing runs)"})
    for name, tag, kind in (("lora_decoder_dtr_oof", "samba_oof_samft_lora", "samft"),
                            ("head_sam_embed_dtr_oof", "samba_hz_oof_emb", "head")):
        runs, info = [], []
        for s in range(3):
            j, b = up / f"{tag}_s{s}.json", up / f"{tag}_s{s}_boot.json"
            if not (j.exists() and b.exists()):
                print(f"missing {j.name} or {b.name}")
                continue
            res = load(j)
            runs.append(run_rows(res, load(b)))
            ep, n_ep = selected_epoch(res)
            info.append({"seed": s, "selected_epoch": ep, "epochs_run": n_ep, "best_val_F": res.get("best_val_F")})
        if runs:
            m = method(runs, {"seeds": info})
            m["mean_minus_plain_decoder_mean"] = {ds: m["mean"][ds]["Fmax"] - out["decoder_dtr_oof"]["mean"][ds]["Fmax"]
                                                  for ds in SETS}
            out[name] = m
    p = Path(args.out) / "summary.json"
    p.write_text(json.dumps(out, indent=1))
    for name in ("decoder_dtr_oof", "lora_decoder_dtr_oof", "head_sam_embed_dtr_oof"):
        if name not in out:
            continue
        m = out[name]
        print(f"\n{name} ({m['n_runs']} runs)")
        for r, rows in m["runs"].items():
            print(f"  {r}: " + "  ".join(f"{ds} {rows[ds]['Fmax']:.4f} ({rows[ds]['gain']:+.4f} "
                                          f"[{rows[ds]['ci'][0]:+.4f}, {rows[ds]['ci'][1]:+.4f}]"
                                          f"{'*' if rows[ds]['excl0'] else ''})" for ds in SETS))
        print("  mean: " + "  ".join(f"{ds} {m['mean'][ds]['Fmax']:.4f} ({m['mean'][ds]['gain']:+.4f})" for ds in SETS))
        if "seeds" in m:
            print("  epochs: " + str(m["seeds"]))
    print(f"\nwrote {p}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("check-f")
    a.add_argument("new")
    a.add_argument("ref")
    a.add_argument("datasets", nargs="+")
    a.add_argument("--tol", type=float, default=5e-4)
    a = sub.add_parser("check-boot")
    a.add_argument("new")
    a.add_argument("ref")
    a = sub.add_parser("summary")
    a.add_argument("--out", default=str(ROOT / "results" / "dec16_adapt"))
    args = ap.parse_args()
    {"check-f": check_f, "check-boot": check_boot, "summary": summary}[args.cmd](args)


if __name__ == "__main__":
    main()
