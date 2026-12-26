"""Dec 25 (reviews dec25b r1, r3, r4, r5): a strong frozen image feature without SAM, in place of SAM's image embedding,
for the DUTS-TR head (scripts/train_head.py --sam-embed --embed-source dinov2).

DINOv2 ViT-L/14 (timm vit_large_patch14_dinov2.lvd142m, weights from a local safetensors file), the image resized to
448 x 448 (as SAM resizes to 1024 x 1024) with ImageNet normalization, the 32 x 32 patch tokens of the last block
(prefix tokens dropped), projected by PCA to 256 channels (SAM's embedding has 256), stored float16 as 256 x 32 x 32 at
output/dinov2_embed/<ds>/<id>[_f].npy. The head projects any embedding by a 1x1 convolution and resizes it bilinearly to
its levels, so the 32 x 32 grid needs no other change.

  python -I scripts/dinov2_embed.py fit-pca --n 600            PCA on the tokens of 600 random DUTS-TR images (seed 0)
  python -I scripts/dinov2_embed.py embed --datasets DUTS-TR --flip
  python -I scripts/dinov2_embed.py embed --datasets MSOD MSRA-B1K
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from sodsam import data

WEIGHTS = os.environ.get("DINOV2_WEIGHTS", str(Path.home() / "sodsam/weights_nonsam/dinov2_vitl14/model.safetensors"))
SIZE, GRID, DIM = 448, 32, 256
OUT = data.OUT_ROOT / "dinov2_embed"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def build(device="cuda", size=SIZE):
    import timm
    m = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=True, img_size=size,
                          pretrained_cfg_overlay=dict(file=WEIGHTS), num_classes=0)
    assert m.patch_embed.grid_size == (size // 14, size // 14), m.patch_embed.grid_size
    return m.eval().to(device)


@torch.no_grad()
def tokens(model, img, device="cuda"):
    """img: H x W x 3 uint8 RGB -> g*g x 1024 float32 patch tokens, at the model's input size (g = size / 14)."""
    import cv2
    size = model.patch_embed.img_size[0]
    g = size // 14
    x = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    x = torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1))[None].to(device)
    f = model.forward_features(x)[0, model.num_prefix_tokens:]
    assert f.shape[0] == g * g, f.shape
    return f.float().cpu().numpy()


# Dec 27 (reviews dec26c r2, r3): the full DINOv2 feature, all 1024 channels of the last block at 896 pixels, whose
# 64 x 64 patch grid matches SAM's embedding, without PCA (the head's 1x1 convolution learns the projection). 8 MB per
# image in float16, so the cache lives on node-local disk (DINOV2_FULL_DIR).
SIZE_FULL, GRID_FULL, DIM_FULL = 896, 64, 1024


def full_dir():
    return Path(os.environ.get("DINOV2_FULL_DIR", str(data.OUT_ROOT / "dinov2_full")))


def embedding_full(model, img):
    """DIM_FULL x GRID_FULL x GRID_FULL float16"""
    assert model.patch_embed.img_size[0] == SIZE_FULL
    return tokens(model, img).T.reshape(DIM_FULL, GRID_FULL, GRID_FULL).astype(np.float16)


def embed_full(datasets, flip):
    model = build(size=SIZE_FULL)
    for ds in datasets:
        d = full_dir() / ds
        d.mkdir(parents=True, exist_ok=True)
        ids = data.list_ids(ds)
        done = 0
        for i in ids:
            img = data.load_image(ds, i)
            for f in ([False, True] if flip else [False]):
                p = d / f"{i}{'_f' if f else ''}.npy"
                if p.exists():
                    continue
                np.save(p, embedding_full(model, img[:, ::-1].copy() if f else img))
                done += 1
        n = len(list(d.glob("*.npy")))
        assert n >= len(ids) * (2 if flip else 1), (ds, n)
        print(f"{ds}: {done} new, {n} stored in {d}", flush=True)


def load_pca():
    z = np.load(OUT / "pca.npz")
    return z["mean"], z["proj"]


def embedding(model, img, pca=None):
    """the stored embedding: DIM x GRID x GRID float16"""
    mean, proj = pca if pca is not None else load_pca()
    t = (tokens(model, img) - mean) @ proj                                   # GRID*GRID x DIM
    return t.T.reshape(DIM, GRID, GRID).astype(np.float16)


def fit_pca(n):
    model = build()
    ids = data.list_ids("DUTS-TR")
    rng = np.random.default_rng(0)
    pick = rng.choice(len(ids), size=n, replace=False)
    s, ss, cnt = None, None, 0
    for j in pick:
        t = tokens(model, data.load_image("DUTS-TR", ids[j])).astype(np.float64)
        s = t.sum(0) if s is None else s + t.sum(0)
        ss = t.T @ t if ss is None else ss + t.T @ t
        cnt += t.shape[0]
    mean = s / cnt
    cov = ss / cnt - np.outer(mean, mean)
    w, v = np.linalg.eigh(cov)
    order = np.argsort(w)[::-1]
    w, v = w[order], v[:, order]
    proj = v[:, :DIM].astype(np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "pca.npz", mean=mean.astype(np.float32), proj=proj, explained=(w[:DIM].sum() / w.sum()))
    print(f"PCA on {n} DUTS-TR images ({cnt} tokens): {DIM} components explain {w[:DIM].sum() / w.sum():.3f} of the variance")


def embed(datasets, flip):
    model = build()
    pca = load_pca()
    for ds in datasets:
        d = OUT / ds
        d.mkdir(parents=True, exist_ok=True)
        ids = data.list_ids(ds)
        done = 0
        for i in ids:
            img = data.load_image(ds, i)
            for f in ([False, True] if flip else [False]):
                p = d / f"{i}{'_f' if f else ''}.npy"
                if p.exists():
                    continue
                np.save(p, embedding(model, img[:, ::-1].copy() if f else img, pca))
                done += 1
        n = len(list(d.glob("*.npy")))
        assert n >= len(ids) * (2 if flip else 1), (ds, n)
        print(f"{ds}: {done} new, {n} stored", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fit-pca", "embed", "embed-full"])
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--datasets", nargs="+", default=[])
    ap.add_argument("--flip", action="store_true")
    a = ap.parse_args()
    if a.mode == "fit-pca":
        fit_pca(a.n)
    elif a.mode == "embed":
        embed(a.datasets, a.flip)
    else:
        embed_full(a.datasets, a.flip)
