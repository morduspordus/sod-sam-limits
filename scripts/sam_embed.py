"""Cache SAM 2.1's image embedding (the 256 x 64 x 64 feature map that its mask decoder reads) for every image,
as float16 .npy under <OUT_ROOT>/sam_embed/<dataset>/<id>.npy (Dec 9 reviews: a fusion head on SAM's frozen
features). The embedding is of the whole image (SAM 2 resizes it to 1024 x 1024 without padding, so the 64 x 64
grid covers the image like the head's 352 x 352 input). It does not depend on the SOD model.
--flip also stores the embedding of the horizontally flipped image as <id>_f.npy (for flip augmentation in
training, so that the flipped sample sees the true embedding of the flipped image).

  python scripts/sam_embed.py --datasets MSRA-B4K --flip
  python scripts/sam_embed.py --datasets MSOD MSRA-B1K DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from tqdm import tqdm

from sodsam import data
from sodsam.sam_prompting import SamRunner


def embed_dir(dataset):
    return data.OUT_ROOT / "sam_embed" / dataset


def embedding(sam, img):
    sam.set_image(img)
    e = sam.predictor._features["image_embed"]
    assert tuple(e.shape) == (1, 256, 64, 64), tuple(e.shape)
    return e[0].float().cpu().numpy().astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--flip", action="store_true")
    args = ap.parse_args()
    sam = SamRunner()
    for ds in args.datasets:
        out = embed_dir(ds)
        out.mkdir(parents=True, exist_ok=True)
        for id_ in tqdm(data.list_ids(ds), desc=ds, mininterval=60):
            targets = [(out / f"{id_}.npy", False)] + ([(out / f"{id_}_f.npy", True)] if args.flip else [])
            if all(p.exists() for p, _ in targets):
                continue
            img = data.load_image(ds, id_)
            for p, flip in targets:
                if not p.exists():
                    x = np.ascontiguousarray(img[:, ::-1]) if flip else img
                    np.save(p, embedding(sam, x))
        print(ds, "embeddings", len(list(out.glob("*.npy"))), flush=True)


if __name__ == "__main__":
    main()
