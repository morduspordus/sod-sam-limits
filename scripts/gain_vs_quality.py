"""Is the vote's gain explained by how good the SOD map is on the image, or by the SOD model? (IJCV W5)

For each SOD model m (the seven of Fig. 2 of the paper), benchmark and image i:
  F_sod(i)  per-image F of the SOD map at the threshold that gives the SOD map its dataset Fmax,
  F_vote(i) per-image F of the vote (output/<m>/<ds>/gc_zoom) at the vote's dataset Fmax threshold,
  gain(i) = F_vote(i) - F_sod(i).
The mean of gain(i) over a benchmark's images is exactly Fmax(vote) - Fmax(SOD map) (checked below).

Per benchmark, pooled over models: the mean gain in bins of F_sod (the same bins for every model), and a least-squares
fit gain ~ model + bin(F_sod). Its model coefficients are the models' gains at equal per-image quality (averaged
over the pooled bin distribution). If the old, weak models still gain more there, model strength acts beyond the
per-image quality of the map. Intervals: paired bootstrap over images (the same resample for all models).

  python scripts/gain_vs_quality.py --workers 30
"""
import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

from sodsam import data, metrics

MODELS = ["u2netp", "u2net", "selfreformer", "mdsam", "vscode", "vstpp", "samba"]
BINS = [0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0001]


def _image(id_, ds):
    g = data.load_gt(ds, id_)
    out = []
    for m in MODELS:
        for sub in ("sod", "gc_zoom"):
            p = data.read_png(data.run_dir(m, ds, sub) / f"{id_}.png")
            if p.shape != g.shape:
                p = cv2.resize(p, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR)
            out.append(metrics.f_curve(p, g).astype(np.float64))     # float64: the mean-gain check needs it
    return np.stack(out)                                                    # (2 * models) x 256


def fit(gain, fbin, nb):
    """gain, fbin: models x images. Returns per-model coefficients of gain ~ model + bin, centred so that each
    coefficient is the model's predicted mean gain over the pooled bin distribution."""
    nm, n = gain.shape
    X = np.zeros((nm * n, nm + nb - 1))
    X[np.arange(nm * n), np.repeat(np.arange(nm), n)] = 1
    b = fbin.reshape(-1)
    for k in range(1, nb):
        X[b == k, nm + k - 1] = 1
    coef, *_ = np.linalg.lstsq(X, gain.reshape(-1), rcond=None)
    share = np.bincount(b, minlength=nb) / b.size
    bin_eff = np.concatenate([[0.0], coef[nm:]])
    return coef[:nm] + share @ bin_eff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=data.EVAL_DATASETS)
    ap.add_argument("--b", type=int, default=500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default="gain_vs_quality")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    nb = len(BINS) - 1
    res = {"models": MODELS, "bins": BINS}
    with Pool(args.workers) as pool:
        for ds in args.datasets:
            ids = data.list_ids(ds)[: args.limit]
            C = np.stack(pool.map(partial(_image, ds=ds), ids, chunksize=32), 1)   # (2*models) x images x 256
            sod, vote = C[0::2], C[1::2]
            ts, tv = sod.mean(1).argmax(-1), vote.mean(1).argmax(-1)             # dataset Fmax thresholds
            n = C.shape[1]
            fs = np.stack([sod[k, :, ts[k]] for k in range(len(MODELS))])           # models x images
            fv = np.stack([vote[k, :, tv[k]] for k in range(len(MODELS))])
            gain = fv - fs
            fmax_s, fmax_v = sod.mean(1).max(-1), vote.mean(1).max(-1)
            assert np.allclose(gain.mean(1), fmax_v - fmax_s, atol=1e-6)
            fbin = np.digitize(fs, BINS[1:-1])
            adj = fit(gain, fbin, nb)
            boot_adj, boot_raw = [], []
            for _ in range(args.b):
                ix = rng.integers(0, n, n)
                boot_raw.append(gain[:, ix].mean(1))
                boot_adj.append(fit(gain[:, ix], fbin[:, ix], nb))
            boot_adj, boot_raw = np.array(boot_adj), np.array(boot_raw)
            binned = {}
            for k, m in enumerate(MODELS):
                binned[m] = [[float(gain[k][fbin[k] == j].mean()) if (fbin[k] == j).any() else None,
                              int((fbin[k] == j).sum())] for j in range(nb)]
            # slope of gain on F_sod within each model
            slope = {m: float(np.polyfit(fs[k], gain[k], 1)[0]) for k, m in enumerate(MODELS)}
            res[ds] = {"n": n, "fmax_sod": fmax_s.tolist(), "fmax_vote": fmax_v.tolist(),
                       "gain_raw": gain.mean(1).tolist(),
                       "gain_raw_ci": np.percentile(boot_raw, [2.5, 97.5], 0).T.tolist(),
                       "gain_adj": adj.tolist(), "gain_adj_ci": np.percentile(boot_adj, [2.5, 97.5], 0).T.tolist(),
                       "binned": binned, "slope": slope}
            print(ds, n, flush=True)
            for k, m in enumerate(MODELS):
                print(f"  {m:12s} Fsod {fmax_s[k]:.4f} vote {fmax_v[k]:.4f} gain {gain[k].mean():+.4f} "
                      f"adj {adj[k]:+.4f} [{np.percentile(boot_adj[:, k], 2.5):+.4f}, "
                      f"{np.percentile(boot_adj[:, k], 97.5):+.4f}] slope {slope[m]:+.3f} | "
                      + " ".join("--" if v[0] is None else f"{v[0]:+.3f}({v[1]})" for v in binned[m]), flush=True)
    out = Path(__file__).resolve().parents[1] / "results" / "dec10"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.tag}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
