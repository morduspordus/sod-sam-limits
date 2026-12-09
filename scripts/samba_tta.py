"""Samba (CVPR 2025) test-time augmentation maps (Dec 9 reviews: a TTA baseline, and SOD-only "second opinions"
for a SAM-free null of the vote). Runs inside the official repo (copy to ~/samba/Samba/test/, run from
~/samba/Samba with PYTHONPATH as in infer.sbatch). Same model loading and output processing as
test_rgb_sodsam.py (sigmoid, min-max normalization, resize back to the image size), per variant:
  flip   the horizontally flipped image at the default 448 x 448 input, prediction flipped back
  s384   the image resized to 384 x 384
  s512   the image resized to 512 x 512
Maps are written to <out>/<variant>/<dataset>/<id>.png (the layout run_sod.py --import-dir reads).

  DATASETS="MSOD MSRA-B DUTS-TE ..." python -u test/samba_tta.py --out /u801/oveksler/samba/preds_tta
"""
import argparse
import os

import cv2
import numpy as np
import torch
from torch.utils import data
from torchvision import transforms

import transform_single
from models.SalMamba_single import Model
from rgb_dataset import Dataset

VARIANTS = {"flip": (448, True), "s384": (384, False), "s512": (512, False)}

ap = argparse.ArgumentParser()
ap.add_argument("--model_path", default="./checkpoints/Samba/rgb_datasets/Samba_rgb.pth")
ap.add_argument("--out", required=True)
ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
ap.add_argument("--num_thread", type=int, default=4)
args = ap.parse_args()
datasets = os.environ.get("DATASETS", "MSOD DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS").split()

model = Model().cuda()
model.load_pretrain_model(args.model_path)
_ck = torch.load(args.model_path, map_location="cpu")
_sd = model.state_dict()
_bad = [k for k in _ck if not k.endswith(("total_ops", "total_params")) and (k not in _sd or _ck[k].shape != _sd[k].shape)]
_miss = [k for k in _sd if k not in _ck]
print("checkpoint tensors:", len(_ck), "model tensors:", len(_sd), "unmatched:", len(_bad), "missing:", len(_miss), flush=True)
assert not _bad and not _miss, (_bad[:5], _miss[:5])
model.eval()

for variant in args.variants:
    size, flip = VARIANTS[variant]
    tf = transforms.Compose([transform_single.FixedResize(size=(size, size)),
                             transform_single.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                             transform_single.ToTensor()])
    for ds in datasets:
        loader = data.DataLoader(Dataset(datasets=[ds], transform=tf, mode="test"), batch_size=1,
                                 num_workers=args.num_thread, shuffle=False)
        out_dir = os.path.join(args.out, variant, ds)
        os.makedirs(out_dir, exist_ok=True)
        n = 0
        try:
            for b in loader:
                name, size_hw = b["name"][0], b["size"]
                path = os.path.join(out_dir, os.path.splitext(name)[0] + ".png")
                if os.path.exists(path):
                    continue
                image = b["image"].cuda()
                with torch.no_grad():
                    out, _ = model(torch.flip(image, [3]) if flip else image)
                    pre = torch.sigmoid(out[0][0])
                    if flip:
                        pre = torch.flip(pre, [-1])
                    pre = (pre - pre.min()) / (pre.max() - pre.min())
                pre = np.squeeze(pre.cpu().numpy()) * 255
                pre = cv2.resize(pre, (int(size_hw[0][1]), int(size_hw[0][0])))
                cv2.imwrite(path, pre)
                n += 1
        except Exception as e:   # e.g. an input size the backbone does not accept: report and go on
            print(f"{variant} {ds}: FAILED after {n} images: {type(e).__name__}: {e}", flush=True)
            break
        print(f"{variant} {ds}: wrote {n} maps, {len(os.listdir(out_dir))} in {out_dir}", flush=True)
print("SAMBA_TTA_DONE", flush=True)
