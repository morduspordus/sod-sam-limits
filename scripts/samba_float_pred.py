"""Dec 17 (CVIU reviews: is the vote's gain for Samba an artifact of the 8-bit, saturated map?): Samba's maps without the
8-bit quantization. Runs Samba's official test code (test/test_rgb_sodsam.py, the script that made the paper's maps:
same dataset lists, FixedResize to 448 x 448, ImageNet normalization, batch 1, sigmoid, per-image min-max
normalization, times 255, cv2.resize to the image size (bilinear, on the float map), cv2.imwrite) and, besides the PNG
that the official script writes, keeps per image <out>/<dataset>/<name stem>.npz with
    m      float32, image size: the float map in 0..255 that cv2.imwrite rounds to the PNG (min-max normalized sigmoid,
           resized); pipeline.load_sod_float reads it as the unquantized map
    z      float16, 448 x 448: Samba's logits (pre-sigmoid) of the first output, the map's source
    smin, smax: the sigmoid's min and max over the 448 x 448 map (the min-max normalization)
The PNGs go to <out>/png/<dataset>/<name> (official file names). --no-float writes only the PNGs (checkpoint maps).

Run from ~/samba/Samba with PYTHONPATH=$PWD:$PWD/dataset:$PWD/transform and Samba's venv:
  python -u <sod_sam>/scripts/samba_float_pred.py --model_path ./checkpoints/Samba/rgb_datasets/Samba_rgb.pth \
      --out ~/sodsam/output/samba_float --datasets MSOD MSRA-B DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS SOC-Val
"""
import argparse
import os
import time

import cv2
import numpy as np
import torch
from torch.utils import data
from torchvision import transforms

import transform_single
from models.SalMamba_single import Model
from rgb_dataset import Dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="./checkpoints/Samba/rgb_datasets/Samba_rgb.pth")
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="+", required=True, help="Samba dataset names (rgb_dataset/<name>/test.txt)")
    ap.add_argument("--input_size", type=int, default=448)
    ap.add_argument("--num_thread", type=int, default=4)
    ap.add_argument("--no-float", action="store_true", help="only the PNGs (as the official script)")
    args = ap.parse_args()

    tf = transforms.Compose([
        transform_single.FixedResize(size=(args.input_size, args.input_size)),
        transform_single.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        transform_single.ToTensor()])
    model = Model().cuda()
    assert os.path.exists(args.model_path), args.model_path
    model.load_pretrain_model(args.model_path)
    # the same completeness check as test_rgb_sodsam.py
    ck = torch.load(args.model_path, map_location="cpu")
    sd = model.state_dict()
    bad = [k for k in ck if not k.endswith(("total_ops", "total_params")) and (k not in sd or ck[k].shape != sd[k].shape)]
    miss = [k for k in sd if k not in ck]
    print("checkpoint", args.model_path, "tensors:", len(ck), "model tensors:", len(sd), "unmatched:", len(bad),
          "missing:", len(miss), flush=True)
    assert not bad and not miss, (bad[:5], miss[:5])
    model.eval()

    for ds in args.datasets:
        t0 = time.time()
        loader = data.DataLoader(Dataset(datasets=[ds], transform=tf, mode="test"), batch_size=1,
                                 num_workers=args.num_thread, drop_last=True, shuffle=False)
        png_dir = os.path.join(args.out, "png", ds)
        npz_dir = os.path.join(args.out, ds)
        os.makedirs(png_dir, exist_ok=True)
        if not args.no_float:
            os.makedirs(npz_dir, exist_ok=True)
        n = 0
        for batch in loader:
            image, name, size = batch["image"], batch["name"], batch["size"]
            assert batch["dataset"][0] == ds
            with torch.no_grad():
                out, _ = model(image.cuda())
                z = out[0][0]
                # exactly the official post-processing (test_rgb_sodsam.py)
                sig = torch.nn.Sigmoid()(z)
                smin, smax = torch.min(sig), torch.max(sig)
                pre1 = (sig - smin) / (smax - smin)
                pre1 = np.squeeze(pre1.cpu().data.numpy()) * 255
                pre1 = cv2.resize(pre1, (int(size[0][1]), int(size[0][0])))
            cv2.imwrite(os.path.join(png_dir, name[0]), pre1)
            if not args.no_float:
                np.savez_compressed(os.path.join(npz_dir, os.path.splitext(name[0])[0] + ".npz"),
                                    m=pre1.astype(np.float32), z=np.squeeze(z.cpu().numpy()).astype(np.float16),
                                    smin=np.float64(smin.item()), smax=np.float64(smax.item()))
            n += 1
        print(f"{ds}: {n} images in {time.time() - t0:.0f}s (float {'off' if args.no_float else 'on'})", flush=True)
    print("SAMBA_FLOAT_PRED_DONE", flush=True)


if __name__ == "__main__":
    main()
