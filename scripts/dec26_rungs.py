"""Dec 26 (reviews dec26 items 1-3): the second protocol's rungs with both prompts and the matched non-SAM learners, on the
five benchmarks and the three held-out sets, scored by F^max and at validation thresholds, nested over runs.

Columns (all read from maps):
  sod                     the Samba map
  vote, vote_p2           the vote with the paper's prompt (gc_zoom) and retuned on the box prompt's masks (gc_p2), binary
  conf_p2                 SAM's most confident mask with the box prompt (sam_mask_zoom_logit_box, scores.json), binary
Groups (soft maps; one or three runs):
  head                    our first-protocol head, first run (held-out maps samba_hz_ho), as the held-out family
  head_p2                 our head retrained on the box prompt's masks (samba_hzp2_s0-2, maps of jobs/dec26/evalonly)
  oof, oofemb, colreg     DUTS-TR heads, paper's prompt (held-out maps _ho, validation maps _tune)
  oof_p2, oofemb_p2       DUTS-TR heads on the box prompt's masks (jobs/dec26/p2heads)
  dec, lora               SAM's decoder, + LoRA, adapted on DUTS-TR, paper's prompt
  dec4k, dec4k_p2         SAM's decoder adapted on MSRA-B4K, both prompts (benchmarks only)
  dec_p2, lora_p2         the same with the box prompt (Dec 22; held-out and validation maps of the re-evaluation, _rv)
  dino                    DUTS-TR head with DINOv2's embedding in place of SAM's (Dec 25)
  fresh                   SAM's encoder + LoRA with a re-initialized decoder (Dec 25)
  nosam                   DUTS-TR head without SAM's inputs or any embedding (Dec 16; benchmarks only)
  dinonm, embnm           DUTS-TR head without SAM's masks, with DINOv2's or SAM's embedding (jobs/dec26/nomask)
  dlora                   DINOv2 ViT-L/14 + LoRA in place of SAM's encoder, decoder re-initialized (jobs/dec26/dinolora)
  nonsam                  the ImageNet Hiera-L control at 448 px (Dec 25; benchmarks only)
A group is used on a dataset only if every run has maps there; its validation threshold (each run's own: the index that
maximizes the mean F over MSOD + MSRA-B1K pooled) only if every run has validation maps; otherwise its Ftune is missing.

Paired 95% bootstrap over images (2000 resamples, rng 0 per dataset), each resample drawing one run per group. Pairs:
every column and group minus sod, the paper's rungs minus vote and the box prompt's minus vote_p2, each box-prompt group
minus its paper-prompt counterpart, and the control pairs (CONTROL_PAIRS). A secondary Holm family (post hoc, fixed
here on Dec 26 after the first family): the box prompt's rungs head_p2, oof_p2, oofemb_p2, dec_p2, lora_p2, conf_p2
against vote_p2 on the three held-out sets (18 tests), for each measure; two-sided bootstrap p as dec24_heldout_holm.

Checks (asserted unless --smoke): every run's F^max equals the value its training or evaluation json stored (1e-3; maps
are 8-bit PNGs; the json is searched in REF_DIRS), the Samba map's and the two votes' F^max on the held-out sets equal
heldout_holm.json (1e-9; the vote maps of jobs/dec26/votep2 and votep1ho against the votes computed on the fly), and the
existing runs' validation thresholds equal heldout_holm_ftune.json and ctrl_compare.json.

  python scripts/dec24_thur_run.py scripts/dec26_rungs.py --workers 8 [--smoke 40]
"""
import argparse
import json
import os
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from sodsam import data, metrics

ROOT = Path(__file__).resolve().parents[1]
H = os.path.expanduser("~/sodsam")
BENCH = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]
HELD = ["HRSOD-TE-1k", "UHRSD-TE-1k", "THUR15K"]
VAL = ["MSOD", "MSRA-B1K"]
M = "samba"
COLS = {"sod": ("run", M), "vote": ("sub", "gc_zoom"), "vote_p2": ("sub", "gc_p2"),
        "conf_p2": ("conf", "sam_mask_zoom_logit_box")}
S3 = range(3)
GROUPS = {   # name -> list of (benchmark tag, held-out tag, validation tag)
    "head": [("samba_hz", "samba_hz_ho", "samba_hz")],
    "head_p2": [(f"samba_hzp2_s{s}",) * 3 for s in S3],
    "oof": [(f"samba_hz_oof_s{s}", f"samba_hz_oof_s{s}_ho", f"samba_hz_oof_s{s}_tune") for s in S3],
    "oofemb": [(f"samba_hz_oof_emb_s{s}", f"samba_hz_oof_emb_s{s}_ho", f"samba_hz_oof_emb_s{s}_tune") for s in S3],
    "colreg": [(f"samba_hz_oof_colreg_s{s}", f"samba_hz_oof_colreg_s{s}_ho", f"samba_hz_oof_colreg_s{s}_tune") for s in S3],
    "oof_p2": [(f"samba_hz_oof_p2_s{s}",) * 3 for s in S3],
    "oofemb_p2": [(f"samba_hz_oof_emb_p2_s{s}",) * 3 for s in S3],
    "dec": [(t,) * 3 for t in ("samba_oof_samft", "samba_oof_samft_s1", "samba_oof_samft_s2")],
    "lora": [(f"samba_oof_samft_lora_s{s}",) * 3 for s in S3],
    "dec_p2": [(t, t + "_rv", t + "_rv") for t in ("samba_oof_samft_p2", "samba_oof_samft_p2_s1", "samba_oof_samft_p2_s2")],
    "lora_p2": [(t, t + "_rv", t + "_rv") for t in ("samba_oof_samft_lora_p2", "samba_oof_samft_lora_p2_s1",
                                                    "samba_oof_samft_lora_p2_s2")],
    # SAM's decoder adapted on MSRA-B4K (first protocol's data): the Dec 9 runs re-evaluated (jobs/dec26/evalfix, _rv,
    # benchmark maps included) and the box-prompt runs of Dec 22 (benchmark maps kept, validation maps _rv)
    "dec4k": [(t + "_rv",) * 3 for t in ("samba_samft", "samba_samft_s1", "samba_samft_s2")],
    "dec4k_p2": [(t, t + "_rv", t + "_rv") for t in ("samba_samft_p2", "samba_samft_p2_s1", "samba_samft_p2_s2")],
    "dino": [(f"samba_hz_oof_dino_s{s}",) * 3 for s in S3],
    "fresh": [(f"samba_oof_freshdec_lora_s{s}",) * 3 for s in S3],
    "nosam": [(f"samba_hz_oof_nosam_s{s}",) * 3 for s in S3],
    "dinonm": [(f"samba_hz_oof_dinonm_s{s}",) * 3 for s in S3],
    "embnm": [(f"samba_hz_oof_embnm_s{s}",) * 3 for s in S3],
    "dlora": [(f"samba_oof_dlora_s{s}",) * 3 for s in S3],
    "nonsam": [(f"nonsam448_lora_s{s}",) * 3 for s in S3],
    # Dec 27 (reviews dec26c item 4): dinonm with the full DINOv2 feature (1024 channels, 896 px, 64 x 64 grid, no PCA),
    # jobs/dec27/dinofull.sbatch; its seed 2 ran as a separate job (dinofull_s2.sbatch, tag _s2sep)
    "dinofull": [("samba_hz_oof_dinofull_s0",) * 3, ("samba_hz_oof_dinofull_s1",) * 3,
                 ("samba_hz_oof_dinofull_s2sep",) * 3],
    # Dec 27 (reviews dec27): SAM's pretrained trunk with everything else random, as the DINOv2 network (r3 M5, r5 M5,
    # jobs/dec27/samtrunk.sbatch), and the DUTS-TR head with VST++-T's out-of-fold map in place of SAM's masks (r3 M2,
    # jobs/dec27/vstt_*.sbatch)
    "strunk": [(f"samba_oof_strunk_s{s}",) * 3 for s in S3],
    "vstt": [(f"samba_hz_oof_vstt_s{s}",) * 3 for s in S3],
    # Dec 27 evening (reviews dec27c r2 M5): the MSRA-B4K decoders on the held-out sets (jobs/dec27/dec4k_held, tags
    # <t>_rvho), as separate groups that exist only there (benchmark tag without maps), so that dec4k and every earlier
    # group keep their resamples; validation maps those of dec4k (_rv)
    "dec4kh": [("none_dec4kh", t + "_rvho", t + "_rv") for t in ("samba_samft", "samba_samft_s1", "samba_samft_s2")],
    "dec4kh_p2": [("none_dec4kh", t + "_rvho", t + "_rv") for t in ("samba_samft_p2", "samba_samft_p2_s1",
                                                                    "samba_samft_p2_s2")],
    # Jan 1 (review dec30b r01 M1, M5): our first-protocol head as a gated correction of the vote (jobs/jan01/vres_head,
    # epoch -1 = the vote in the selection), and the adapted networks as gated corrections of the Samba map
    # (jobs/jan01/resid_lora): SAM + LoRA (lres) and the ImageNet Hiera-L control at 448 px (nres)
    "vres": [(f"samba_hzvres_s{s}",) * 3 for s in S3],
    "lres": [(f"samba_oof_lres_s{s}",) * 3 for s in S3],
    "nres": [(f"nonsam448_res_s{s}",) * 3 for s in S3],
}
# Groups added after the Dec 26 results: each draws its run picks from its own generator (seed NEW_SEED), so that every
# earlier group's resamples, and hence every number of rungs.json of Dec 26 and of the groups added before, stay exactly
# the same (dinofull keeps the generator rng(1) it had alone in rungs_dec27.json).
NEW_GROUPS = ["dinofull", "strunk", "vstt", "dec4kh", "dec4kh_p2", "vres", "lres", "nres"]
NEW_SEED = {"dinofull": 1, "strunk": 2, "vstt": 3, "dec4kh": 4, "dec4kh_p2": 5, "vres": 6, "lres": 7, "nres": 8}
P1 = ["head", "dec4k", "oof", "oofemb", "colreg", "dec", "lora", "dino", "fresh", "nosam", "dinonm", "embnm", "dlora", "nonsam",
      "dinofull", "strunk", "vstt", "dec4kh", "vres", "lres", "nres"]
P2 = {"head_p2": "head", "dec4k_p2": "dec4k", "oof_p2": "oof", "oofemb_p2": "oofemb", "dec_p2": "dec", "lora_p2": "lora",
      "dec4kh_p2": "dec4kh"}
# The confirmatory held-out family (Sect. 4.6): its seven rungs. Dec 27 evening (reviews dec27c r1 M3, r2 M1), post hoc:
# the same rungs also against the Samba map (soft against soft under F^max), and every measure also at cross-fitted
# thresholds on the held-out sets ("fsplit": each map's threshold chosen on the other half of the same set, halves by
# the parity of the image's position in the sorted id list), each family Holm-corrected over its 21 tests.
FAMILY1 = ["head", "conf_p2", "oof", "oofemb", "colreg", "dec", "lora"]
CONTROL_PAIRS = [("dinonm", "nosam"), ("embnm", "nosam"), ("dinonm", "embnm"), ("oofemb", "embnm"), ("dino", "dinonm"),
                 ("oof", "nosam"), ("dino", "oofemb"), ("dlora", "lora"), ("dlora", "fresh"), ("dlora", "nonsam"),
                 ("fresh", "lora"), ("lora", "nonsam"), ("conf_p2", "vote"), ("vote_p2", "vote"),
                 ("dinofull", "embnm"), ("dinofull", "nosam"), ("dinofull", "dinonm"),
                 ("strunk", "dlora"), ("strunk", "fresh"), ("strunk", "lora"),
                 ("vstt", "oof"), ("vstt", "nosam"), ("vstt", "colreg"),
                 # Dec 27 evening (r2 M5): the training-data contrast off the benchmarks, same network on DUTS-TR vs MSRA-B4K
                 ("dec", "dec4kh"), ("dec_p2", "dec4kh_p2"), ("oof", "head"), ("oof_p2", "head_p2"),
                 # Jan 1 (review dec30b r01 M1, M5): the residual probes against their plain counterparts and each other
                 ("vres", "head"), ("lres", "lora"), ("nres", "nonsam"), ("lres", "nres")]
FAMILY2 = ["head_p2", "oof_p2", "oofemb_p2", "dec_p2", "lora_p2", "conf_p2"]
REF_DIRS = [ROOT / "results" / "head", ROOT / "results" / "samft", Path(H) / "up" / "dec26"] + \
           [Path(H) / c / "results" / s for c in ("code_dec18", "code_dec9", "code_dec23") for s in ("head", "samft", "heads")]


def tag_of(g, j, ds):
    b, h, v = GROUPS[g][j]
    return v if ds in VAL else (h if ds in HELD else b)


def has_maps(tag, ds):
    d = data.run_dir(tag, ds, "sod")
    return d.is_dir() and len(os.listdir(d)) >= len(data.list_ids(ds))


def read(col, ds, id_, scores):
    kind, spec = col
    if kind == "run":
        return data.read_png(data.run_dir(spec, ds, "sod") / f"{id_}.png")
    if kind == "sub":
        return data.read_png(data.run_dir(M, ds, spec) / f"{id_}.png")
    k = int(np.argmax(scores[id_])) + 1
    return (data.read_png(data.run_dir(M, ds, spec) / f"{id_}_{k}.png") > 0).astype(np.uint8) * 255


def _curves(id_, ds, cols, scores):
    gt = data.load_gt(ds, id_)
    out = []
    for c in cols:
        p = read(c, ds, id_, scores)
        assert p.shape == gt.shape, (ds, id_, c, p.shape, gt.shape)
        out.append(metrics.f_curve(p, gt))
    return np.stack(out)


def stored_fmax(tag, ds):
    names = [tag, tag + "_eval"]
    for d in REF_DIRS:
        for n in names:
            f = d / f"{n}.json"
            if f.exists():
                t = json.loads(f.read_text()).get("test", {})
                if ds in t:
                    return t[ds]["Fmax"], str(f)
    return None, None


def pval(d):
    return min(1.0, (2 * min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1))


def holm(ps):
    order = np.argsort(ps)
    m, adj, run = len(ps), np.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--smoke", type=int, default=0, help="first N images per set; no checks")
    ap.add_argument("--out", default="results/dec26_rungs/rungs.json")
    ap.add_argument("--runmean", action="store_true",
                    help="Dec 29 check (not the paper's numbers): each resample draws a group's k runs with replacement "
                         "and averages them (interval of the k-run mean) instead of drawing one run (interval of a "
                         "single run); image resamples W unchanged. Default off: output bit-identical to before.")
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    lim = (lambda ids: ids[:args.smoke]) if args.smoke else (lambda ids: ids)
    held_ref = json.loads((Path(H) / "code_dec26" / "results_ref" / "heldout_holm.json").read_text())["datasets"] \
        if not args.smoke else None
    thr_ref = {}
    for f in ("heldout_holm_ftune.json", "ctrl_compare.json"):
        p = Path(H) / "code_dec26" / "results_ref" / f
        if p.exists():
            thr_ref.update(json.loads(p.read_text())["thresholds"])
    res = {"b": args.b, "smoke": args.smoke, "groups": {g: [list(r) for r in rs] for g, rs in GROUPS.items()},
           "datasets": {}, "checks": []}
    with Pool(args.workers) as pool:
        # validation thresholds (curve index) of every run with validation maps
        thr, avail_val = {}, {}
        for g, rs in GROUPS.items():
            ok = all(has_maps(tag_of(g, j, ds), ds) for j in range(len(rs)) for ds in VAL)
            avail_val[g] = ok
            if not ok:
                print("no validation maps:", g, flush=True)
                continue
            for j in range(len(rs)):
                cur = []
                for ds in VAL:
                    ids = lim(data.list_ids(ds))
                    cur.append(np.stack(pool.map(partial(_curves, ds=ds, cols=[("run", tag_of(g, j, ds))], scores=None),
                                                 ids, chunksize=16))[:, 0])
                thr[(g, j)] = int(np.argmax(np.concatenate(cur).mean(0)))
        cur = []
        for ds in VAL:
            cur.append(np.stack(pool.map(partial(_curves, ds=ds, cols=[COLS["sod"]], scores=None), lim(data.list_ids(ds)),
                                         chunksize=16))[:, 0])
        thr_sod = int(np.argmax(np.concatenate(cur).mean(0)))
        res["thresholds"] = {"sod": 255 - thr_sod, **{f"{g}_{j}": 255 - i for (g, j), i in thr.items()}}
        print("thresholds (0..255):", json.dumps(res["thresholds"]), flush=True)
        if not args.smoke:      # existing runs: as stored
            assert res["thresholds"]["sod"] == thr_ref["sod"], (res["thresholds"]["sod"], thr_ref["sod"])
            for g in ("head", "oof", "oofemb", "colreg", "dec", "lora", "dino", "fresh"):
                for j in range(len(GROUPS[g])):
                    k = f"{g}_{j}"
                    if k in thr_ref and k in res["thresholds"]:
                        assert res["thresholds"][k] == thr_ref[k], (k, res["thresholds"][k], thr_ref[k])
                        res["checks"].append(f"threshold {k}")
        tests = {"fmax": [], "ftune": []}
        tests1 = {ref: {"fmax": [], "ftune": [], "fsplit": []} for ref in ("vote", "sod")}
        for ds in BENCH + HELD:
            ids = lim(data.list_ids(ds))
            n = len(ids)
            groups = [g for g, rs in GROUPS.items() if all(has_maps(tag_of(g, j, ds), ds) for j in range(len(rs)))]
            cols = [COLS[c] for c in COLS] + [("run", tag_of(g, j, ds)) for g in groups for j in range(len(GROUPS[g]))]
            names = list(COLS) + [(g, j) for g in groups for j in range(len(GROUPS[g]))]
            scores = json.loads((data.run_dir(M, ds, COLS["conf_p2"][1]) / "scores.json").read_text())
            C = np.stack(pool.map(partial(_curves, ds=ds, cols=cols, scores=scores), ids, chunksize=4))     # n x K x 256
            Fm = C.mean(0).max(-1)
            idx = {nm: i for i, nm in enumerate(names)}
            if not args.smoke:
                for g in groups:
                    for j in range(len(GROUPS[g])):
                        t = tag_of(g, j, ds)
                        want, src = stored_fmax(t, ds)
                        if want is not None:
                            assert abs(Fm[idx[(g, j)]] - want) < 1e-3, (ds, t, Fm[idx[(g, j)]], want, src)
                            res["checks"].append(f"{ds} {t}")
                if ds in HELD:
                    for c, k in (("sod", "sod"), ("vote", "vote"), ("vote_p2", "vote_p2"), ("conf_p2", "conf_p2")):
                        if k in held_ref[ds]["Fmax"]:
                            assert abs(Fm[idx[c]] - held_ref[ds]["Fmax"][k]) < 1e-9, (ds, c, Fm[idx[c]], held_ref[ds]["Fmax"][k])
                            res["checks"].append(f"{ds} {c}")
            # per-image F at each column's validation threshold (binary columns: any threshold; groups without
            # validation thresholds: NaN)
            tcol = []
            for nm in names:
                if nm == "sod":
                    tcol.append(thr_sod)
                elif isinstance(nm, str):
                    tcol.append(128)
                else:
                    tcol.append(thr.get(nm, -1))
            tcol = np.array(tcol)
            V = C[np.arange(n)[:, None], np.arange(len(names))[None], np.clip(tcol, 0, 255)[None]]
            V[:, tcol < 0] = np.nan
            # held-out sets: cross-fitted thresholds, each half scored at the threshold that maximizes the other half's
            # mean F (binary columns: any threshold)
            Sx = None
            if ds in HELD:
                half = np.arange(n) % 2
                T2 = np.full((n, len(names)), 128)
                for k, nm in enumerate(names):
                    if isinstance(nm, str) and nm != "sod":
                        continue
                    for h in (0, 1):
                        T2[half != h, k] = int(np.argmax(C[half == h, k].mean(0)))
                Sx = C[np.arange(n)[:, None], np.arange(len(names))[None], T2]
            units = list(COLS) + groups

            def value(m, u, pick=None):
                if u in COLS:
                    return float(m[idx[u]])
                k = len(GROUPS[u])
                if pick is not None:
                    if np.ndim(pick[u]):                    # --runmean: the mean of the drawn runs
                        return float(np.mean([m[idx[(u, int(j))]] for j in pick[u]]))
                    return float(m[idx[(u, pick[u])]])
                return float(np.mean([m[idx[(u, j)]] for j in range(k)]))

            pairs = [(u, "sod") for u in units if u != "sod"]
            pairs += [(u, "vote") for u in P1 if u in groups] + [(u, "vote_p2") for u in list(P2) + ["conf_p2"]
                                                                if u in groups or u == "conf_p2"]
            pairs += [(a, b) for a, b in P2.items() if a in groups and b in groups]
            pairs += [(a, b) for a, b in CONTROL_PAIRS if (a in groups or a in COLS) and (b in groups or b in COLS)]
            rec = {"n": n, "groups": groups}
            rng = np.random.default_rng(0)
            W = [np.bincount(rng.integers(0, n, size=n), minlength=n) / n for _ in range(args.b)]
            PK = [{g: int(rng.integers(0, len(GROUPS[g]))) for g in groups if g not in NEW_GROUPS} for _ in range(args.b)]
            gens = {g: np.random.default_rng(NEW_SEED[g]) for g in NEW_GROUPS}
            for pk in PK:
                pk.update({g: int(gens[g].integers(0, len(GROUPS[g]))) for g in groups if g in NEW_GROUPS})
            if args.runmean:                                # W as above; run draws from their own generator
                gr = np.random.default_rng(100)
                PK = [{g: gr.integers(0, len(GROUPS[g]), size=len(GROUPS[g])) for g in groups} for _ in range(args.b)]
            for meas, mat in (("fmax", None), ("ftune", V)) + ((("fsplit", Sx),) if Sx is not None else ()):
                pt_m = Fm if meas == "fmax" else mat.mean(0)        # NaN for groups without validation thresholds
                rec[meas] = {"means": {u: value(pt_m, u) for u in units}}
                bs = {f"{a}-{b}": [] for a, b in pairs}
                for w, pk in zip(W, PK):
                    m = np.tensordot(w, C, axes=(0, 0)).max(-1) if meas == "fmax" else w @ mat
                    for a, b in pairs:
                        bs[f"{a}-{b}"].append(value(m, a, pk) - value(m, b, pk))
                for a, b in pairs:
                    k = f"{a}-{b}"
                    d = np.array(bs[k])
                    mean = value(pt_m, a) - value(pt_m, b)
                    if not np.isfinite(mean):
                        continue
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    lo90, hi90 = np.percentile(d, [5, 95])       # Dec 27 evening: for equivalence (two one-sided tests)
                    rec[meas][k] = {"mean": mean, "ci": [float(lo), float(hi)], "p": float(pval(d)),
                                    "ci90": [float(lo90), float(hi90)]}
                    if ds in HELD and b == "vote_p2" and a in FAMILY2 and meas != "fsplit":
                        tests[meas].append((ds, k))
                    if ds in HELD and b in ("vote", "sod") and a in FAMILY1:
                        tests1[b][meas].append((ds, k))
                print(ds, meas, " | ".join(f"{k} {v['mean']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]"
                                           for k, v in rec[meas].items() if k != "means"), flush=True)
            res["datasets"][ds] = rec
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(res, indent=1))
    for meas, ts in tests.items():
        if not ts:
            continue
        adj = holm(np.array([res["datasets"][ds][meas][k]["p"] for ds, k in ts]))
        for (ds, k), a in zip(ts, adj):
            res["datasets"][ds][meas][k]["p_holm2"] = float(a)
        res[f"family2_{meas}"] = {"n_tests": len(ts), "sig": [f"{ds} {k}" for (ds, k), a in zip(ts, adj) if a < .05]}
        print("family 2", meas, len(ts), "tests; significant:", res[f"family2_{meas}"]["sig"], flush=True)
    for ref, by in tests1.items():
        for meas, ts in by.items():
            if not ts:
                continue
            adj = holm(np.array([res["datasets"][ds][meas][k]["p"] for ds, k in ts]))
            for (ds, k), a in zip(ts, adj):
                res["datasets"][ds][meas][k][f"p_holm1_{ref}"] = float(a)
            res[f"family1_{ref}_{meas}"] = {"n_tests": len(ts),
                                            "sig": [f"{ds} {k}" for (ds, k), a in zip(ts, adj) if a < .05]}
            print("family 1 vs", ref, meas, len(ts), "tests; significant:", res[f"family1_{ref}_{meas}"]["sig"], flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(f"RUNGS_DONE checks {len(res['checks'])}", flush=True)


if __name__ == "__main__":
    main()
