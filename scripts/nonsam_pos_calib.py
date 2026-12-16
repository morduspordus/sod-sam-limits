"""Dec 17 review: calibrate the position embedding of SAM 2's Hiera-L trunk initialized from the ImageNet Hiera-L.

The ImageNet model's absolute 56 x 56 position embedding is not representable in SAM 2's form (7 x 7 bicubic
background + tiled 8 x 8 window): the least-squares fit (imagenet_hiera.fit_pos_embed) keeps ~75% of its variance and
changes the trunk's stage-4 features markedly. Starting from that fit, only the two position tensors (16,128 numbers;
every other trunk tensor is the ImageNet model's) are optimized so that the trunk reproduces the ImageNet Hiera's own
stage outputs (timm, exact embedding) at 224 x 224 on unlabeled DUTS-TR training images (no labels, no SAM weights);
Adam, lr 1e-4 (cosine), 2000 steps of 16 images, the step (or the least-squares fit itself) selected by the same
feature loss on 256 held-out DUTS-TR images. Checked on held-out ECSSD images: per-stage cosine to timm's features and top-1 agreement of timm's ImageNet
classifier, for the exact embedding, the least-squares fit and the calibrated one.

  python scripts/nonsam_pos_calib.py --out ~/sodsam/weights_nonsam/hiera_l_in1k_sam2pos.pt --report results/nonsam/pos_calib.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from sodsam import data
from sodsam.imagenet_hiera import DEFAULT_WEIGHTS, load_imagenet_hiera
from sodsam.sam_prompting import SAM2_CFG

MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def load224(ds, i, flip=False):
    a = np.array(Image.fromarray(data.load_image(ds, i)).resize((224, 224), Image.BICUBIC))
    if flip:
        a = a[:, ::-1]
    return (torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float() / 255 - MEAN) / STD


def evaluate(trunk, ref, x, logits_ref, pos=None):
    orig = trunk._get_pos_embed
    if pos is not None:
        trunk._get_pos_embed = lambda hw: pos
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=False):
        r = ref.forward_intermediates(x, indices=4, intermediates_only=True)
        s = trunk(x)
        lg = ref.forward_head(s[3].flatten(2).transpose(1, 2))
    trunk._get_pos_embed = orig
    out = {f"stage{k + 1}_cos": float(F.cosine_similarity(s[k].flatten(1), r[k].flatten(1), dim=1).mean())
           for k in range(4)}
    out["top1_agree"] = float((lg.argmax(1) == logits_ref.argmax(1)).float().mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--timm-path", default=os.path.expanduser("~/sodsam/pylib_timm"))
    ap.add_argument("--train-images", type=int, default=4000)
    ap.add_argument("--test-images", type=int, default=200)
    ap.add_argument("--val-images", type=int, default=256)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    dev = "cuda"
    from sam2.build_sam import build_sam2
    model = build_sam2(SAM2_CFG, None, device=dev)
    trunk = model.image_encoder.trunk.eval()
    rep = load_imagenet_hiera(trunk, args.weights)
    sys.path.insert(0, args.timm_path)
    import timm
    ref = timm.create_model("hiera_large_224", pretrained=True,
                            pretrained_cfg_overlay={"file": os.path.expanduser(args.weights)}).to(dev).eval()
    for p in list(trunk.parameters()) + list(ref.parameters()):
        p.requires_grad_(False)
    test_ids = data.list_ids("ECSSD")[: args.test_images]
    xt = torch.stack([load224("ECSSD", i) for i in test_ids]).to(dev)
    with torch.no_grad():
        logits_ref = torch.cat([ref(xt[k:k + 50]) for k in range(0, len(xt), 50)])
    exact = ref.pos_embed.reshape(1, 56, 56, -1)

    def ev(pos=None):
        res = [evaluate(trunk, ref, xt[k:k + 50], logits_ref[k:k + 50], pos) for k in range(0, len(xt), 50)]
        return {key: float(np.mean([r[key] for r in res])) for key in res[0]}

    report = {"mapping": {k: v for k, v in rep.items() if k != "source_unused"}, "args": vars(args)}
    report["exact_pos"] = ev(exact)
    report["lstsq_pos"] = ev()
    print("exact", report["exact_pos"], "\nlstsq", report["lstsq_pos"], flush=True)
    keys = ("pos_embed", "pos_embed_window")
    init = {k: trunk.state_dict()[k].clone() for k in keys}
    trunk.pos_embed.requires_grad_(True)
    trunk.pos_embed_window.requires_grad_(True)
    opt = torch.optim.Adam([trunk.pos_embed, trunk.pos_embed_window], lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    all_ids = data.list_ids("DUTS-TR")
    perm = rng.permutation(len(all_ids))
    train_ids = [all_ids[j] for j in sorted(perm[: args.train_images])]
    # held-out DUTS-TR images (not in the calibration subset) select the step: the feature loss, not ECSSD
    val_ids = [all_ids[j] for j in sorted(perm[args.train_images: args.train_images + args.val_images])]
    xv = torch.stack([load224("DUTS-TR", i) for i in val_ids])
    with torch.no_grad():
        rv = [[t.cpu() for t in ref.forward_intermediates(xv[k:k + 32].to(dev), indices=4, intermediates_only=True)]
              for k in range(0, len(xv), 32)]

    def val_loss():
        with torch.no_grad():
            tot = 0.0
            for n, k in enumerate(range(0, len(xv), 32)):
                s = trunk(xv[k:k + 32].to(dev))
                tot += float(sum(((a - t.to(dev)) ** 2).mean() / t.to(dev).var() for a, t in zip(s, rv[n])))
            return tot / len(rv)

    best = (val_loss(), -1, {k: init[k].clone() for k in keys})
    report["val_curve"] = [(-1, best[0])]
    print(f"step -1 (least-squares fit) val loss {best[0]:.4f}", flush=True)
    t0 = time.time()
    for step in range(args.steps):
        b = rng.choice(len(train_ids), args.batch, replace=False)
        x = torch.stack([load224("DUTS-TR", train_ids[j], flip=bool(rng.random() < 0.5)) for j in b]).to(dev)
        with torch.no_grad():
            r = ref.forward_intermediates(x, indices=4, intermediates_only=True)
        s = trunk(x)
        loss = sum(((a - t) ** 2).mean() / t.var() for a, t in zip(s, r))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % args.val_every == 0 or step == args.steps - 1:
            vl = val_loss()
            report["val_curve"].append((step, vl))
            print(f"step {step} train loss {loss.item():.4f} val loss {vl:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if vl < best[0]:
                best = (vl, step, {k: trunk.state_dict()[k].detach().clone() for k in keys})
    trunk.pos_embed.requires_grad_(False)
    trunk.pos_embed_window.requires_grad_(False)
    with torch.no_grad():
        trunk.pos_embed.copy_(best[2]["pos_embed"])
        trunk.pos_embed_window.copy_(best[2]["pos_embed_window"])
    report["selected_step"], report["selected_val_loss"] = best[1], best[0]
    print(f"selected step {best[1]} (val loss {best[0]:.4f})", flush=True)
    report["calibrated_pos"] = ev()
    report["final_loss"] = float(loss.item())
    report["pos_change_rel"] = {k: float((trunk.state_dict()[k] - init[k]).norm() / init[k].norm()) for k in init}
    print("calibrated", report["calibrated_pos"], report["pos_change_rel"], flush=True)
    pos = {k: trunk.state_dict()[k].detach().cpu().clone() for k in ("pos_embed", "pos_embed_window")}
    Path(os.path.expanduser(args.out)).parent.mkdir(parents=True, exist_ok=True)
    torch.save(pos, os.path.expanduser(args.out))
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=1))
    print("POS_CALIB_DONE", flush=True)


if __name__ == "__main__":
    main()
