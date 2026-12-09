"""Fine-tune SAM 2.1's mask decoder as an SOD refiner (Dec 9 reviews, round 4: does a lightly adapted SAM find the
room that the frozen SAM does not?).

The prompt is exactly the paper's: the zoom-in crop of SamRunner.from_zoom and the soft SOD map (0..255, resized to
256 x 256 with nearest neighbour) as mask logits. SAM's image encoder and prompt encoder stay frozen. Only the mask
decoder is trained, with SAM's single-mask output, on MSRA-B4K (the fusion head's training set), with BCE + soft
Dice against the ground truth of the crop and horizontal flips. The epoch is selected by the mean F^max on MSOD and
MSRA-B1K, as for the head. The refined map (SAM's probability, pasted into the crop, 0 outside it) is written to
<OUT_ROOT>/<sod>_samft/<dataset>/sod/<id>.png and scored on the test sets.

  python scripts/finetune_sam_decoder.py --sod-model samba --epochs 8 --tag samba_samft
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from sodsam import data, metrics
from sodsam.sam_prompting import SamRunner, sod_box

MASK_SIZE = 256


def zoom_crop(sod, threshold=127.0, margin=0.25, max_frac=0.3):
    """The crop (X0, Y0, X1, Y1) of SamRunner.from_zoom, or None for the whole image (same rule and constants)."""
    h, w = sod.shape
    x0, y0, x1, y1 = sod_box(sod, threshold)
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    if bw * bh > max_frac * h * w or min(bw, bh) < 8:
        return None
    mx, my = int(margin * bw), int(margin * bh)
    return max(0, x0 - mx), max(0, y0 - my), min(w, x1 + 1 + mx), min(h, y1 + 1 + my)


def soft_prompt(sod_c, device):
    """SamRunner.from_mask(mode="soft"): the 0..255 map, nearest-resized to 256 x 256, as logits; shape 1x1x256x256."""
    m = np.array(Image.fromarray(sod_c.astype(np.uint8)).resize((MASK_SIZE, MASK_SIZE), Image.NEAREST))
    return torch.from_numpy(m.astype(np.float32))[None, None].to(device)


def forward(runner, img, sod):
    """Logits of SAM's single-mask output at the resolution of the (cropped) image, and the crop."""
    crop = zoom_crop(sod)
    if crop is not None:
        X0, Y0, X1, Y1 = crop
        img, sod = img[Y0:Y1, X0:X1], sod[Y0:Y1, X0:X1]
    pred = runner.predictor
    model = pred.model
    # set_image runs under torch.no_grad (not inference_mode), so its features can feed the trainable decoder
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred.set_image(np.ascontiguousarray(img))
        sparse, dense = model.sam_prompt_encoder(points=None, boxes=None, masks=soft_prompt(sod, runner.device))
        high_res = [f[0].unsqueeze(0) for f in pred._features["high_res_feats"]]
        low, _, _, _ = model.sam_mask_decoder(
            image_embeddings=pred._features["image_embed"][0].unsqueeze(0),
            image_pe=model.sam_prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense, multimask_output=False, repeat_image=False, high_res_features=high_res)
    logits = F.interpolate(low.float(), size=img.shape[:2], mode="bilinear", align_corners=False)[0, 0]
    return logits, crop


def loss_fn(logits, gt):
    bce = F.binary_cross_entropy_with_logits(logits, gt)
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * gt).sum() + 1) / (p.sum() + gt.sum() + 1)
    return bce + dice


def full_map(logits, crop, shape):
    """uint8 map at the image size: SAM's probability inside the crop, 0 outside (as from_zoom pastes)."""
    p = torch.sigmoid(logits).detach().float().cpu().numpy()
    out = np.zeros(shape, np.float32)
    if crop is None:
        out[:] = p
    else:
        X0, Y0, X1, Y1 = crop
        out[Y0:Y1, X0:X1] = p
    return np.round(out * 255).astype(np.uint8)


def inputs(sod_model, ds, id_):
    img = data.load_image(ds, id_)
    sod = data.read_png(data.run_dir(sod_model, ds, "sod") / f"{id_}.png")
    gt = data.load_gt(ds, id_)
    assert sod.shape == gt.shape == img.shape[:2], (ds, id_, sod.shape, gt.shape, img.shape)
    return img, sod, gt


@torch.no_grad()
def evaluate(runner, sod_model, ds, out_tag=None):
    per = []
    for id_ in data.list_ids(ds):
        img, sod, gt = inputs(sod_model, ds, id_)
        logits, crop = forward(runner, img, sod)
        m = full_map(logits, crop, gt.shape)
        if out_tag:
            data.write_png(data.run_dir(out_tag, ds, "sod") / f"{id_}.png", m)
        per.append(metrics.image_scores(m, gt))
    return {k: float(v) for k, v in metrics.aggregate(per).items() if np.isscalar(v)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sod-model", required=True)
    ap.add_argument("--train-dataset", default="MSRA-B4K")
    ap.add_argument("--val-datasets", nargs="+", default=data.TUNE_DATASETS)
    ap.add_argument("--test-datasets", nargs="+", default=data.EVAL_DATASETS + ["SOC-Val"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--accum", type=int, default=8, help="images per optimizer step")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="debug: only this many training images")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    runner = SamRunner()
    model = runner.predictor.model
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dec = model.sam_mask_decoder
    for p in dec.parameters():
        p.requires_grad_(True)
    n_par = sum(p.numel() for p in dec.parameters())
    ids = data.list_ids(args.train_dataset)[: args.limit or None]
    steps = args.epochs * (len(ids) // args.accum)
    opt = torch.optim.AdamW(dec.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(steps, 1), pct_start=0.1)
    out = Path(__file__).resolve().parents[1] / "results" / "samft"
    out.mkdir(parents=True, exist_ok=True)
    print(f"training {len(ids)} images, decoder parameters {n_par}, {steps} steps", flush=True)
    val0 = {ds: evaluate(runner, args.sod_model, ds) for ds in args.val_datasets}
    best_f = float(np.mean([v["Fmax"] for v in val0.values()]))
    best_state = copy.deepcopy(dec.state_dict())
    log = [{"epoch": -1, "val": val0}]
    print("epoch -1 (zero-shot) val F " + " ".join(f"{d}:{v['Fmax']:.4f}" for d, v in val0.items()), flush=True)
    t0 = time.time()
    for ep in range(args.epochs):
        dec.train()
        tot, n = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, id_ in enumerate(rng.permutation(ids)):
            img, sod, gt = inputs(args.sod_model, args.train_dataset, id_)
            if rng.random() < 0.5:
                img, sod, gt = (np.ascontiguousarray(a[:, ::-1]) for a in (img, sod, gt))
            logits, crop = forward(runner, img, sod)
            if crop is not None:
                X0, Y0, X1, Y1 = crop
                gt = gt[Y0:Y1, X0:X1]
            g = torch.from_numpy(gt.astype(np.float32)).to(logits.device)
            loss = loss_fn(logits, g) / args.accum
            loss.backward()
            tot += loss.item() * args.accum
            n += 1
            if (i + 1) % args.accum == 0:
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
        dec.eval()
        val = {ds: evaluate(runner, args.sod_model, ds) for ds in args.val_datasets}
        f = float(np.mean([v["Fmax"] for v in val.values()]))
        log.append({"epoch": ep, "loss": tot / max(n, 1), "val": val, "seconds": time.time() - t0})
        print(f"epoch {ep} loss {tot / max(n, 1):.4f} val F " + " ".join(f"{d}:{v['Fmax']:.4f}" for d, v in val.items())
              + f" ({time.time() - t0:.0f}s)", flush=True)
        if f > best_f:
            best_f = f
            best_state = copy.deepcopy(dec.state_dict())
    dec.load_state_dict(best_state)
    dec.eval()
    torch.save(best_state, out / f"{args.tag}.pt")
    test = {}
    for ds in args.test_datasets:
        test[ds] = evaluate(runner, args.sod_model, ds, out_tag=args.tag)
        print(f"{ds} {args.tag} F={test[ds]['Fmax']:.4f} MAE={test[ds]['MAE']:.4f}", flush=True)
    (out / f"{args.tag}.json").write_text(json.dumps({"args": vars(args), "best_val_F": best_f, "log": log,
                                                      "test": test}, indent=1))
    print("SAMFT_DONE", flush=True)


if __name__ == "__main__":
    main()
