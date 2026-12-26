"""Dec 27 (reviews dec26c item 5): are any SOD300 images (Movahedi and Elder's SOD, 300 BSDS images) also among the
training or tuning images (DUTS-TR, MSRA-B with MSOD) or the benchmarks? Difference hash (16 x 16 of the grayscale
image, 256 bits) of every image; a pair within 20 bits is checked by the Pearson correlation of the two images resized
to 64 x 64 grayscale, and a duplicate needs r > .95. Prints the duplicates and writes results/dec27_sod300_dups.json.

  python -I scripts/dec27_sod300_dupcheck.py --sod-dir data/saliency/SOD/images --workers 12
"""
import argparse
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image

from sodsam import data

ROOT = Path(__file__).resolve().parents[1]
REF = ["DUTS-TR", "MSOD", "MSRA-B1K", "MSRA-B4K", "DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS"]


def _feat(path):
    g = Image.open(path).convert("L")
    a = np.asarray(g.resize((17, 16), Image.BILINEAR), np.float32)
    h = (a[:, 1:] > a[:, :-1]).ravel()
    s = np.asarray(g.resize((64, 64), Image.BILINEAR), np.float32).ravel()
    s = (s - s.mean()) / (s.std() + 1e-6)
    return h, s


def _ref_feat(id_, ds):
    return _feat(data.image_path(ds, id_))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-dir", required=True)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    sod = sorted(p for p in Path(a.sod_dir).iterdir() if p.suffix.lower() in (".jpg", ".png"))
    print("images", len(sod))
    with Pool(a.workers) as pool:
        S = pool.map(_feat, sod)
        Sh = np.stack([h for h, _ in S])
        out = {"n_sod": len(sod), "datasets": {}, "duplicates": []}
        for ds in REF:
            ids = data.list_ids(ds) if ds != "DUTS-TR" else sorted(p.stem for p in data.image_dir(ds).iterdir()
                                                                    if p.suffix.lower() in (".jpg", ".png"))
            R = pool.map(partial(_ref_feat, ds=ds), ids, chunksize=64)
            Rh = np.stack([h for h, _ in R])
            d = (Sh[:, None, :] != Rh[None, :, :]).sum(-1)                  # 300 x n Hamming distances
            cand = np.argwhere(d <= 20)
            dups = []
            for i, j in cand:
                r = float(np.mean(S[i][1] * R[j][1]))
                if r > .95:
                    dups.append({"sod": sod[i].stem, "ref": ids[j], "hamming": int(d[i, j]), "r": r})
            out["datasets"][ds] = {"n": len(ids), "candidates": int(len(cand)), "duplicates": len(dups),
                                   "min_hamming": int(d.min())}
            out["duplicates"] += [dict(x, dataset=ds) for x in dups]
            print(f"{ds}: {len(ids)} images, {len(cand)} within 20 bits, {len(dups)} duplicates, min {d.min()}",
                  flush=True)
    (ROOT / "results" / f"dec27_dups_{Path(a.sod_dir).parent.name}.json").write_text(json.dumps(out, indent=1))
    print("duplicates:", out["duplicates"])


if __name__ == "__main__":
    main()
