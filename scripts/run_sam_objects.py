"""Per-object zoom-in prompt (Dec 8 reviews): one zoom-in prompt per connected component of the thresholded
SOD mask (components of at least 1% of the image, at most four), masks united over the components
(SamRunner.from_zoom_components). Images with at most one component are identical to the paper's zoom-in
prompt, so their masks and scores are copied from output/<sod>/<ds>/sam_mask_zoom/ instead of rerun.
Output: output/<sod>/<ds>/sam_mask_zoomobj/<id>_<k>.png, scores.json, ncomp.json (components per image).

  python scripts/run_sam_objects.py --sod-model samba --datasets MSOD MSRA-B1K MSRA-B4K DUTS-TE ...
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from tqdm import tqdm

from sodsam import data
from sodsam.sam_prompting import SamRunner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    args = ap.parse_args()
    sam = None
    for ds in args.datasets:
        src = data.run_dir(args.sod_model, ds, "sam_mask_zoom")
        dst = data.run_dir(args.sod_model, ds, "sam_mask_zoomobj")
        dst.mkdir(parents=True, exist_ok=True)
        zscores = json.loads((src / "scores.json").read_text())
        f_sc, f_nc = dst / "scores.json", dst / "ncomp.json"
        scores = json.loads(f_sc.read_text()) if f_sc.exists() else {}
        ncomp = json.loads(f_nc.read_text()) if f_nc.exists() else {}
        for n, id_ in enumerate(tqdm(data.list_ids(ds), desc=f"{args.sod_model} {ds}")):
            if id_ in scores:
                continue
            sod = data.read_png(data.run_dir(args.sod_model, ds, "sod") / f"{id_}.png")
            comps = SamRunner.components(sod)
            ncomp[id_] = len(comps)
            if len(comps) <= 1:
                for k in (1, 2, 3):
                    shutil.copyfile(src / f"{id_}_{k}.png", dst / f"{id_}_{k}.png")
                scores[id_] = zscores[id_]
            else:
                if sam is None:
                    sam = SamRunner()
                masks, sc, _ = sam.from_zoom_components(data.load_image(ds, id_), sod, comps)
                for k, mk in enumerate(masks, 1):
                    data.write_png(dst / f"{id_}_{k}.png", mk.astype(np.uint8) * 255)
                scores[id_] = [float(s) for s in sc]
            if n % 500 == 499:
                f_sc.write_text(json.dumps(scores))
                f_nc.write_text(json.dumps(ncomp))
        f_sc.write_text(json.dumps(scores))
        f_nc.write_text(json.dumps(ncomp))
        multi = sum(v > 1 for v in ncomp.values())
        print(f"{args.sod_model} {ds}: {multi} of {len(ncomp)} images have two or more objects", flush=True)


if __name__ == "__main__":
    main()
