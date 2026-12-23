"""Dec 23 (review l, major 6): a non-SAM refiner retrained on the same data as the adapted SAMs.

CascadePSP's refinement network (Cheng et al., CVPR 2020; segmentation_refinement.models.psp.pspnet.RefinementModule,
a ResNet-50 PSPNet in three passes) is trained on DUTS-TR with Samba's out-of-fold maps (output/samba_oof/DUTS-TR,
from Samba models that did not see the image) as the coarse input and the ground truth as the target, the data of
the DUTS-TR adapted SAMs. Initialization:
  imagenet    the backbone from torchvision's ImageNet ResNet-50 (V1; the 6-channel first convolution keeps the RGB
              filters and starts the 3 extra channels at zero), the rest at random: the clean comparison, since the
              published CascadePSP weights were trained on data that include DUT-OMRON and ECSSD
  cascadepsp  the published weights, fine-tuned (the strongest variant, with that caveat)
Training as CascadePSP's: random 224 x 224 crops of the image rescaled to a shorter side of 256 to 480 pixels,
horizontal flips, coarse mask = map > 127 encoded as -1/+1 (Refiner.refine), image in ImageNet normalization;
binary cross-entropy on all six outputs (s8 x3, s4 x2, full), plus L1, L2, and an L1 on Sobel gradients of the full
output; Adam, lr 2.25e-4, decayed by 10 at 2/3 and 5/6 of the iterations; batch 12.
Inference exactly as Refiner.refine (fast=False, L=900, process_high_res_im), RGB image, coarse mask = the SOD map
max-normalized and thresholded at 127/255 (scripts/run_cascadepsp.py; an empty mask keeps the SOD map).
Writes results/cpsp/<tag>.pt and output/<tag>/<ds>/sod/<id>.png.

  python -I scripts/dec23_cpsp_train.py --init imagenet --seed 0 --iters 30000 --tag cpsp_oof_s0 \
      --test-datasets DUTS-TE ECSSD DUT-OMRON PASCAL-S HKU-IS HRSOD-TE-1k UHRSD-TE-1k
"""
import argparse
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from segmentation_refinement.eval_helper import process_high_res_im
from segmentation_refinement.models.psp.pspnet import RefinementModule
from sodsam import data

ROOT = Path(__file__).resolve().parents[1]
IM_T = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
SEG_T = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
OUTS = ["out_28", "out_28_2", "out_28_3", "out_56", "out_56_2", "out_224"]


class OofSet(Dataset):
    def __init__(self, ids, seed, soft=False):
        self.ids, self.seed, self.soft = ids, seed, soft

    def __len__(self):
        return 10 ** 9                                  # sampled by iteration

    def __getitem__(self, k):
        rng = random.Random(self.seed * 1000003 + k)
        i = self.ids[rng.randrange(len(self.ids))]
        img = data.load_image("DUTS-TR", i)
        gt = data.load_gt("DUTS-TR", i).astype(np.uint8)
        seg = data.read_png(data.run_dir("samba_oof", "DUTS-TR", "sod") / f"{i}.png")
        if not self.soft:                               # CascadePSP's binary coarse mask (0/1, times 255 below)
            seg = (seg > 127).astype(np.uint8)
        h, w = gt.shape
        s = rng.uniform(256, 480) / min(h, w)
        size = (max(224, round(w * s)), max(224, round(h * s)))
        img = cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
        gt = cv2.resize(gt, size, interpolation=cv2.INTER_NEAREST)
        seg = cv2.resize(seg, size, interpolation=cv2.INTER_LINEAR if self.soft else cv2.INTER_NEAREST)
        y, x = rng.randrange(size[1] - 223), rng.randrange(size[0] - 223)
        img, gt, seg = img[y:y + 224, x:x + 224], gt[y:y + 224, x:x + 224], seg[y:y + 224, x:x + 224]
        if rng.random() < 0.5:
            img, gt, seg = img[:, ::-1], gt[:, ::-1], seg[:, ::-1]
        seg = np.ascontiguousarray(seg) if self.soft else np.ascontiguousarray(seg) * 255   # uint8 0..255 either way
        return (IM_T(np.ascontiguousarray(img)), SEG_T(seg),
                torch.from_numpy(np.ascontiguousarray(gt)).float()[None])


def build(init):
    m = RefinementModule()
    if init == "imagenet":
        sd = torch.load(os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth"), map_location="cpu")
        w = sd["conv1.weight"]
        w6 = torch.zeros(64, 6, 7, 7)
        w6[:, :3] = w
        sd["conv1.weight"] = w6
        sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
        res = m.feats.load_state_dict(sd, strict=False)
        assert not res.unexpected_keys and not res.missing_keys, res
    else:
        sd = torch.load(os.path.expanduser("~/.segmentation-refinement/model"), map_location="cpu")
        m.load_state_dict({k[7:]: v for k, v in sd.items()})
    return m


def sobel(x):
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=x.device).view(1, 1, 3, 3)
    return torch.sqrt(F.conv2d(x, kx, padding=1) ** 2 + F.conv2d(x, kx.transpose(2, 3), padding=1) ** 2 + 1e-8)


def train(args, model, dev):
    ids = data.list_ids("DUTS-TR")
    have = data.run_dir("samba_oof", "DUTS-TR", "sod")
    ids = [i for i in ids if (have / f"{i}.png").exists()]
    assert len(ids) > 10000, len(ids)
    loader = DataLoader(OofSet(ids, args.seed, args.soft_input), batch_size=args.batch, num_workers=args.workers, pin_memory=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [args.iters * 2 // 3, args.iters * 5 // 6], 0.1)
    model.train()
    t0, it = time.time(), 0
    for im, seg, gt in loader:
        im, seg, gt = im.to(dev), seg.to(dev), gt.to(dev)
        out = model(im, seg)
        loss = sum(F.binary_cross_entropy_with_logits(out[k], gt) for k in OUTS)
        p = out["pred_224"]
        loss = loss + F.l1_loss(p, gt) + F.mse_loss(p, gt) + F.l1_loss(sobel(p), sobel(gt))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        it += 1
        if it % 500 == 0 or it == 1:
            print(f"it {it} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
        if it >= args.iters:
            break
    return model


def coarse_mask(sod):
    if sod.max() == 0:
        return None
    return ((255.0 * sod / sod.max()) >= 127).astype(np.uint8) * 255


@torch.no_grad()
def infer(args, model, dev):
    model.eval()
    for ds in args.test_datasets:
        out = data.run_dir(args.tag, ds, "sod")
        out.mkdir(parents=True, exist_ok=True)
        ids = data.list_ids(ds)
        for n, i in enumerate(ids):
            sod = data.read_png(data.run_dir("samba", ds, "sod") / f"{i}.png")
            cm = sod if args.soft_input else coarse_mask(sod)      # soft input: the map itself, 0..255
            if cm is None:
                data.write_png(out / f"{i}.png", sod)
                continue
            img = data.load_image(ds, i)
            im_t = IM_T(img).unsqueeze(0).to(dev)
            seg_t = SEG_T(cm if args.soft_input else (cm > 127).astype(np.uint8) * 255).unsqueeze(0).to(dev)
            pred = process_high_res_im(model, im_t, seg_t, 900)
            data.write_png(out / f"{i}.png", (pred[0, 0].cpu().numpy() * 255).astype(np.uint8))
        assert len(list(out.glob("*.png"))) == len(ids), (ds, out)
        print(f"wrote {len(ids)} maps to {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", choices=["imagenet", "cascadepsp"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2.25e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--test-datasets", nargs="+", default=data.EVAL_DATASETS)
    ap.add_argument("--smoke", action="store_true", help="20 iterations and 5 test images per set (code test)")
    ap.add_argument("--soft-input", action="store_true",
                    help="Dec 23: the coarse input is the soft map (0..255 scaled to -1..1), not the mask at 127, in training and inference, as SAM's prompt sees the soft map")
    ap.add_argument("--infer-only", action="store_true",
                    help="no training: load results/cpsp/<tag>.pt and write the maps of the test sets not yet complete")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda"
    if args.smoke:
        args.iters = 20
        _orig = data.list_ids
        data.list_ids = lambda name: _orig(name) if name == "DUTS-TR" else _orig(name)[:5]
    ck = ROOT / "results" / "cpsp"
    if args.infer_only:
        model = RefinementModule()
        model.load_state_dict(torch.load(ck / f"{args.tag}.pt", map_location="cpu"))
        model = model.to(dev)
        done = [d for d in args.test_datasets
                if len(list(data.run_dir(args.tag, d, "sod").glob("*.png"))) == len(data.list_ids(d))]
        args.test_datasets = [d for d in args.test_datasets if d not in done]
        print(f"infer only; complete already: {done}; to do: {args.test_datasets}", flush=True)
    else:
        model = build(args.init).to(dev)
        model = train(args, model, dev)
        ck.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ck / f"{args.tag}.pt")
    infer(args, model, dev)
    print("CPSP_DONE", flush=True)


if __name__ == "__main__":
    main()
