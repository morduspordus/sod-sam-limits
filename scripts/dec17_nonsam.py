"""Dec 17 review: is the gain of LoRA + decoder (Table S-adapt-oof) due to SAM's pretraining, and do the plain decoder's
controls (training-set size, map source; Table S-oof) hold for it? (jobs/dec17_nonsam)

  check-run JSON BOOT     a finished run: all six test sets scored, bootstrap present with the same n; prints the
                          validation curve and the selected epoch
  summary [--out DIR]     per-run F^max and gains with paired 95% intervals, means over runs, validation curves, for
                          A (no SAM pretraining: timm trunk; ported trunk), B1 (3950-image DUTS-TR subset), B2 (MSRA-B4K with the
                          half-DUTS-TR models' maps), next to the SAM LoRA run and the plain decoder (local results)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dec16_adapt import SETS, load, method, run_rows, selected_epoch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def val_curve(res):
    return [(e["epoch"], float(np.mean([v["Fmax"] for v in e["val"].values()]))) for e in res.get("log", []) if "val" in e]


def check_run(args):
    res, boot = load(args.json), load(args.boot)
    missing = [ds for ds in SETS if ds not in res["test"] or f"x-sod/{ds}" not in boot]
    if missing:
        sys.exit(f"CHECK_RUN FAILED {args.json}: missing {missing}")
    rows = run_rows(res, boot)                   # asserts equal n
    ep, n_ep = selected_epoch(res)
    print("val curve (epoch, mean F^max MSOD + MSRA-B1K): "
          + " ".join(f"{e}:{f:.4f}" for e, f in val_curve(res)))
    print(f"selected epoch {ep} of {n_ep} run; best val F {res.get('best_val_F')}")
    for ds in SETS:
        r = rows[ds]
        print(f"  {ds:10s} F^max {r['Fmax']:.4f}  gain {r['gain']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]"
              f"{'*' if r['excl0'] else ''}  n {r['n']}")
    print(f"CHECK_RUN OK {args.json}")


def collect(d, tag, seeds=(0, 1, 2), boot_name=None):
    runs, info = [], []
    for s in seeds:
        j = d / f"{tag}_s{s}.json"
        b = d / (boot_name(s) if boot_name else f"{tag}_s{s}_boot.json")
        if not (j.exists() and b.exists()):
            print(f"missing {j} or {b}")
            continue
        res = load(j)
        runs.append(run_rows(res, load(b)))
        ep, n_ep = selected_epoch(res)
        info.append({"seed": s, "selected_epoch": ep, "epochs_run": n_ep, "best_val_F": res.get("best_val_F"),
                     "val_curve": val_curve(res)})
    return method(runs, {"seeds": info}) if runs else None


def summary(args):
    up = ROOT / "results" / "dec17_nonsam"
    out = {"protocol": "as Table S-adapt-oof: epoch selected on MSOD + MSRA-B1K, applied to the released Samba's maps; "
                       "gain = F^max - F^max of the Samba map, paired bootstrap over images (2000 resamples, rng 0)"}
    m = {}
    # A: the faithful control (ImageNet Hiera-L in its own timm code); A_ported: the earlier port into SAM 2's Hiera
    # (position embedding not representable: stage-4 cosine 0.61 with the original), a sensitivity row
    m["A_timm_trunk_lora_8ep"] = collect(up, "nonsam_timm_lora8")    # timm_run8.sbatch (18 h guard)
    m["A_timm_trunk_lora_5h_guard"] = collect(up, "nonsam_timm_lora")  # timm_run.sbatch: 5 h guard, 4 / 3 epochs
    m["A_ported_trunk_lora_8ep"] = collect(up, "nonsam_lora")
    m["sam_lora_dtr_oof"] = collect(ROOT / "results" / "dec16_adapt", "samba_oof_samft_lora")
    m["sam_lora_dtr_oof_nofallback"] = collect(up, "samba_oof_samft_lora_nofb", seeds=(0,))
    m["B1_sam_lora_sub3950_oof"] = collect(up, "samba_oof_sub3950_lora")
    m["B2_sam_lora_b4k_half_maps"] = collect(up, "samba_half_samft_lora")
    # the plain decoder (Table S-oof)
    oof, seeds = ROOT / "results" / "dec9c" / "oof", ROOT / "results" / "dec10" / "seeds"
    plain = [run_rows(load(oof / "samba_oof_samft.json"), load(oof / "oof_samba_oof_samft_boot.json"))]
    plain += [run_rows(load(seeds / f"samba_oof_samft_s{s}.json"), load(seeds / f"samba_oof_samft_s{s}_boot.json"))
              for s in (1, 2)]
    m["plain_decoder_dtr_oof"] = method(plain)
    m["plain_decoder_sub3950_oof"] = collect(ROOT / "results" / "dec11", "samba_oof_sub3950")
    m["plain_decoder_b4k_half_maps"] = collect(ROOT / "results" / "dec12_cluster", "samba_half_samft")
    m = {k: v for k, v in m.items() if v}
    ref = m.get("sam_lora_dtr_oof")
    for k, v in m.items():
        if ref and k != "sam_lora_dtr_oof":
            v["mean_minus_sam_lora_mean"] = {ds: v["mean"][ds]["Fmax"] - ref["mean"][ds]["Fmax"] for ds in SETS}
    out.update(m)
    p = Path(args.out) / "summary.json"
    p.write_text(json.dumps(out, indent=1))
    for name, v in m.items():
        print(f"\n{name} ({v['n_runs']} runs)")
        for r, rows in v["runs"].items():
            print(f"  {r}: " + "  ".join(f"{ds} {rows[ds]['Fmax']:.4f} ({rows[ds]['gain']:+.4f} "
                                          f"[{rows[ds]['ci'][0]:+.4f}, {rows[ds]['ci'][1]:+.4f}]"
                                          f"{'*' if rows[ds]['excl0'] else ''})" for ds in SETS))
        print("  mean: " + "  ".join(f"{ds} {v['mean'][ds]['Fmax']:.4f} ({v['mean'][ds]['gain']:+.4f})" for ds in SETS))
        if "mean_minus_sam_lora_mean" in v:
            print("  mean - SAM LoRA mean: " + "  ".join(f"{ds} {d:+.4f}" for ds, d in v["mean_minus_sam_lora_mean"].items()))
        for s in v.get("seeds", []):
            print(f"  seed {s['seed']}: selected epoch {s['selected_epoch']} of {s['epochs_run']}; val "
                  + " ".join(f"{e}:{f:.4f}" for e, f in s["val_curve"]))
    print(f"\nwrote {p}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("check-run")
    a.add_argument("json")
    a.add_argument("boot")
    a = sub.add_parser("summary")
    a.add_argument("--out", default=str(ROOT / "results" / "dec17_nonsam"))
    args = ap.parse_args()
    {"check-run": check_run, "summary": summary}[args.cmd](args)


if __name__ == "__main__":
    main()
