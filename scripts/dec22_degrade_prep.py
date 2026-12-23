"""Dec 22 (draft7 review, major 4 / question 2): separate DUTS-TR's images and labels from the accuracy of its maps.

The out-of-fold maps of DUTS-TR come from two Samba models trained on its halves. Fold A trains on the even positions
of the sorted DUTS-TR list (make_folds.py) and predicts the odd ones ("DUTS-TR-A" in Samba's test code), so on the odd
half its maps are out-of-fold. Its early checkpoints (oof_early, epochs 2/3/5) give weaker out-of-fold maps of the
SAME images. This script, CPU only:
  1. reads Samba's test-code maps of fold A at --epochs on DUTS-TR-A (~/samba/preds_ep/A_early_ep<K>_trA/DUTS-TR-A/
     Mamba), keeps the DUTS-TR ids that have a mask (data.list_ids), and checks they are the odd half;
  2. checks that samba_oof's maps of these ids are fold A's epoch-50 maps (imported the same way, asserted equal);
  3. F^max on the odd half of samba_oof (fold A, epoch 50) and of every early epoch; and, for the target, F^max of
     the half models' maps on MSRA-B4K (samba_half, the "MSRA-B4K with the maps of the two half models" run);
  4. with --import K: writes output/samba_oofA_ep<K>/DUTS-TR/sod/<id>.png for the odd ids (sodsam Precomputed, as
     run_sod.py --import-dir), links every other dataset to output/samba (as samba_oof), and writes the id list
     results/dec22_degrade/odd_ids.txt used by scripts/dec22_ft_ids.py.

  python -I scripts/dec22_degrade_prep.py --epochs 2 3 5 --workers 15 [--import 2]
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
from sodsam.sod_models import Precomputed

ROOT = Path(__file__).resolve().parents[1]
PRED = Path(os.path.expanduser("~/samba/preds_ep"))
FOLD_A_EP50 = Path(os.path.expanduser("~/samba/preds_oof/foldA/DUTS-TR-A/Mamba"))
OTHERS = ["DUTS-TE", "ECSSD", "DUT-OMRON", "PASCAL-S", "HKU-IS", "MSOD", "MSRA-B1K", "MSRA-B4K", "SOC-Val"]


def _curve(id_, ds, src):
    gt = data.load_gt(ds, id_)
    if isinstance(src, Path):
        m = Precomputed(src).load(id_, gt.shape)
    else:
        m = data.read_png(data.run_dir(src, ds, "sod") / f"{id_}.png")
    assert m.shape == gt.shape, (ds, id_, m.shape, gt.shape)
    return metrics.f_curve(m, gt)


def _same(id_):
    gt = data.load_gt("DUTS-TR", id_)
    a = Precomputed(FOLD_A_EP50).load(id_, gt.shape)
    b = data.read_png(data.run_dir("samba_oof", "DUTS-TR", "sod") / f"{id_}.png")
    return bool(np.array_equal(a, b))


def fmax(pool, ids, ds, src):
    return float(np.mean(pool.map(partial(_curve, ds=ds, src=src), ids, chunksize=32), axis=0).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", nargs="+", type=int, default=[2, 3, 5])
    ap.add_argument("--import", dest="imp", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    assert metrics.BETA2 == 0.3
    all_ids = data.list_ids("DUTS-TR")
    fold = Path(os.path.expanduser("~/samba/Samba/rgb_dataset/DUTS-TR-A"))

    def fold_ids(name):
        return {Path(l.split()[0]).stem for l in (fold / name).read_text().splitlines() if l.strip()}

    test_a, train_a = fold_ids("test.txt"), fold_ids("train.txt")   # make_folds.py: odd / even positions of 10553
    assert len(test_a) + len(train_a) == 10553 and not test_a & train_a, (len(test_a), len(train_a))
    res = {"epochs": {}}
    with Pool(args.workers) as pool:
        dirs = {k: PRED / f"A_early_ep{k}_trA" / "DUTS-TR-A" / "Mamba" for k in args.epochs}
        id_sets = []
        for k, d in dirs.items():
            have = {p.stem for p in d.glob("*.png")}
            id_sets.append({i for i in all_ids if i in have})
            print(f"epoch {k}: {len(have)} maps, {len(id_sets[-1])} with a DUTS-TR mask", flush=True)
        ids = sorted(set.intersection(*id_sets))
        assert all(s == set(ids) for s in id_sets), "the epochs predict different images"
        ep50 = {p.stem for p in FOLD_A_EP50.glob("*.png")}
        assert set(ids) == {i for i in all_ids if i in ep50}, "not the same images as fold A's epoch-50 maps"
        assert set(ids) == {i for i in all_ids if i in test_a}, "not fold A's predicted (odd) half"
        assert not set(ids) & train_a, "fold A trained on some of these images"
        same = pool.map(_same, ids, chunksize=32)
        assert all(same), f"samba_oof differs from fold A epoch 50 on {len(same) - sum(same)} images"
        print(f"{len(ids)} odd-half images; samba_oof = fold A epoch-50 maps on all of them", flush=True)
        res["n"] = len(ids)
        res["oof_ep50"] = fmax(pool, ids, "DUTS-TR", "samba_oof")
        print(f"odd half, fold A epoch 50 (samba_oof): F^max {res['oof_ep50']:.4f}", flush=True)
        for k, d in dirs.items():
            res["epochs"][k] = fmax(pool, ids, "DUTS-TR", d)
            print(f"odd half, fold A epoch {k}: F^max {res['epochs'][k]:.4f}", flush=True)
        res["target_msra_b4k_half"] = fmax(pool, data.list_ids("MSRA-B4K"), "MSRA-B4K", "samba_half")
        print(f"target: MSRA-B4K, half models (samba_half): F^max {res['target_msra_b4k_half']:.4f}", flush=True)
    od = ROOT / "results" / "dec22_degrade"
    od.mkdir(parents=True, exist_ok=True)
    (od / "prep.json").write_text(json.dumps(res, indent=1))
    if args.imp:
        k = args.imp
        tag = f"samba_oofA_ep{k}"
        out = data.run_dir(tag, "DUTS-TR", "sod")
        assert not out.exists(), out
        out.mkdir(parents=True)
        src = Precomputed(dirs[k])
        for i in ids:
            data.write_png(out / f"{i}.png", src.load(i, data.load_gt("DUTS-TR", i).shape))
        for ds in OTHERS:
            link = data.OUT_ROOT / tag / ds
            if not link.exists():
                os.symlink(data.OUT_ROOT / "samba" / ds, link)
        (od / "odd_ids.txt").write_text("\n".join(ids) + "\n")
        print(f"imported {len(ids)} maps into {out}; linked {OTHERS}; wrote {od / 'odd_ids.txt'}")


if __name__ == "__main__":
    main()
