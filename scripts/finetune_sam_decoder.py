"""Fine-tune SAM 2.1's mask decoder as an SOD refiner (Dec 9 reviews, round 4: does a lightly adapted SAM find the
room that the frozen SAM does not?).

The prompt is exactly the paper's: the zoom-in crop of SamRunner.from_zoom and the soft SOD map (0..255, resized to
256 x 256 with nearest neighbour) as mask logits. SAM's image encoder and prompt encoder stay frozen. Only the mask
decoder is trained, with SAM's single-mask output, on MSRA-B4K (the fusion head's training set), with BCE + soft
Dice against the ground truth of the crop and horizontal flips. The epoch is selected by the mean F^max on MSOD and
MSRA-B1K, as for the head. The refined map (SAM's probability, pasted into the crop, 0 outside it) is written to
<OUT_ROOT>/<sod>_samft/<dataset>/sod/<id>.png and scored on the test sets.

  python scripts/finetune_sam_decoder.py --sod-model samba --epochs 8 --tag samba_samft

Round-5 reviews: --lora-rank R also adapts the image encoder, with low-rank adapters (LoRA, B initialized to 0)
on the qkv projection of every Hiera attention block, trained with --lora-lr; the encoder then runs with
gradients (set_image_grad, the body of SAM2ImagePredictor.set_image without its no_grad).
--train-dataset DUTS-TR with --sod-model samba_oof trains on the out-of-fold Samba maps of DUTS-TR.

Dec 17 review (is the LoRA run's gain due to SAM's pretraining?): --init imagenet_hiera builds the same SAM 2.1 model
without SAM's checkpoint: the Hiera-L trunk is loaded from the ImageNet Hiera-L (sodsam/imagenet_hiera.py), the FPN
neck, prompt encoder and mask decoder keep SAM 2's default (random) initialization. Trained: the same LoRA and the
mask decoder, plus the parts on the prompt's path that are no longer pretrained (neck, the prompt encoder's
mask-embedding branch, no_mem_embed), at the decoder's learning rate. The saved state then also holds the neck, the
whole prompt encoder (with its random Fourier position matrix) and no_mem_embed, so --eval-only rebuilds the model.
Dec 20 review (does the adapted gain need the SOD map at all?): --image-only gives SAM the whole image with no mask
prompt (prompt encoder's no-mask embedding, no zoom-in crop), so the decoder learns saliency from the image alone; the
SOD model's map is read but unused, and the output is scored as before.
--no-dyn-fallback switches off SAM 2's dynamic fallback of the single-mask output (in eval mode, an unstable output
token 0 is replaced by the multimask token, 1-3, of highest predicted IoU): these tokens and the IoU head get no
training signal, so for a decoder without SAM's pretraining they are untrained.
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


class LoRALinear(torch.nn.Module):
    """y = W x + b + (alpha / r) B A x, with the base layer frozen; B = 0 at the start, so y is unchanged."""

    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = torch.nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) / base.in_features ** 0.5)
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

    def forward(self, x):
        return self.base(x) + (x @ self.A.t().to(x.dtype) @ self.B.t().to(x.dtype)) * self.scale


def add_lora(model, r, alpha):
    """LoRA on the qkv projection of every Hiera block; returns the new parameters."""
    params = []
    for blk in model.image_encoder.trunk.blocks:
        lin = LoRALinear(blk.attn.qkv, r, alpha)
        blk.attn.qkv = lin
        params += [lin.A, lin.B]
    return params


def set_image_grad(pred, image):
    """SAM2ImagePredictor.set_image without @torch.no_grad (same body), so the encoder's LoRA gets gradients."""
    pred.reset_predictor()
    pred._orig_hw = [image.shape[:2]]
    x = pred._transforms(image)[None, ...].to(pred.device)
    backbone_out = pred.model.forward_image(x)
    _, vision_feats, _, _ = pred.model._prepare_backbone_features(backbone_out)
    if pred.model.directly_add_no_mem_embed:
        vision_feats[-1] = vision_feats[-1] + pred.model.no_mem_embed
    feats = [feat.permute(1, 2, 0).view(1, -1, *feat_size)
             for feat, feat_size in zip(vision_feats[::-1], pred._bb_feat_sizes[::-1])][::-1]
    pred._features = {"image_embed": feats[-1], "high_res_feats": feats[:-1]}
    pred._is_image_set = True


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


def logit_prompt(sod_c, device):
    """SamRunner.from_mask(mode="logit"): 2 * logit of the max-normalized map clipped to [0.01, 0.99], from the map
    nearest-resized to 256 x 256 (normalized by the maximum of the full-size map, as from_mask); shape 1x1x256x256."""
    m = np.array(Image.fromarray(sod_c.astype(np.uint8)).resize((MASK_SIZE, MASK_SIZE), Image.NEAREST))
    s = np.clip(m.astype(np.float64) / (sod_c.max() + 1e-13), 0.01, 0.99)
    return torch.from_numpy((2 * np.log(s / (1 - s))).astype(np.float32))[None, None].to(device)


IMAGE_ONLY = False     # --image-only (set in main): no zoom-in crop and no mask prompt, so nothing of the SOD map
# Jan 1 (CVIU review dec30b r01 M5: SAM-free learners end below the map they refine): --residual makes the output the
# SOD map's logit plus the network's output times a scalar gate GATE that starts at 0, so before training every network,
# SAM's or a control, outputs the SOD map itself (up to the clip to [0.01, 0.99] and 0 outside the zoom-in crop), and
# epoch -1 competes in the selection. The gate is trained at --gate-lr without weight decay and saved with the model.
RESIDUAL = False
GATE = None
# Dec 22 (CVIU review, adapted SAMs with the box prompt): "soft" is the paper's first prompt; "logit_box" is the box
# prompt (run_sam.py mask_zoom_logit_box = SamRunner.from_zoom(mode="logit", box=True)): the logit encoding of the map
# plus the box of the thresholded map in the crop's coordinates, embedded exactly as SAM2ImagePredictor.predict does.
PROMPT = "soft"


def prompt_points(pred, sod_c):
    """The box of SamRunner.from_mask(box=True) as SAM2ImagePredictor._predict feeds it to the prompt encoder:
    transformed by _prep_prompts (normalize_coords=True) and merged into points with labels 2, 3."""
    box = np.asarray(sod_box(sod_c, 127.0), dtype=np.float32)
    _, _, _, unnorm_box = pred._prep_prompts(None, None, box, None, True)
    box_coords = unnorm_box.reshape(-1, 2, 2)
    box_labels = torch.tensor([[2, 3]], dtype=torch.int, device=unnorm_box.device).repeat(box_coords.size(0), 1)
    return box_coords, box_labels


def forward(runner, img, sod, grad_encoder=False):
    """Logits of SAM's single-mask output at the resolution of the (cropped) image, and the crop."""
    crop = None if IMAGE_ONLY else zoom_crop(sod)
    if crop is not None:
        X0, Y0, X1, Y1 = crop
        img, sod = img[Y0:Y1, X0:X1], sod[Y0:Y1, X0:X1]
    pred = runner.predictor
    model = pred.model
    # set_image runs under torch.no_grad (not inference_mode), so its features can feed the trainable decoder
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if grad_encoder:
            set_image_grad(pred, np.ascontiguousarray(img))
        else:
            pred.set_image(np.ascontiguousarray(img))
        if IMAGE_ONLY:
            points, masks = None, None
        elif PROMPT == "logit_box":
            points, masks = prompt_points(pred, sod), logit_prompt(sod, runner.device)
        else:
            points, masks = None, soft_prompt(sod, runner.device)
        sparse, dense = model.sam_prompt_encoder(points=points, boxes=None, masks=masks)
        high_res = [f[0].unsqueeze(0) for f in pred._features["high_res_feats"]]
        low, _, _, _ = model.sam_mask_decoder(
            image_embeddings=pred._features["image_embed"][0].unsqueeze(0),
            image_pe=model.sam_prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense, multimask_output=False, repeat_image=False, high_res_features=high_res)
    logits = F.interpolate(low.float(), size=img.shape[:2], mode="bilinear", align_corners=False)[0, 0]
    if RESIDUAL:       # the SOD map's logit (map / 255 clipped to [0.01, 0.99]) plus the gated network output
        s = np.clip(sod.astype(np.float32) / 255.0, 0.01, 0.99)
        logits = torch.from_numpy(np.log(s / (1 - s))).to(logits.device) + GATE * logits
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
    ap.add_argument("--subset", type=int, default=0,
                    help="> 0: train on a fixed random subset of this many training images (Dec 11 size control)")
    ap.add_argument("--subset-seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--lora-rank", type=int, default=0, help="> 0: LoRA of this rank on the encoder's qkv layers")
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--max-hours", type=float, default=0,
                    help="> 0: stop training after the epoch that passes this wall time (the best epoch is kept)")
    ap.add_argument("--eval-only", action="store_true",
                    help="no training: load results/samft/<tag>.pt (the saved best state) and evaluate the test sets")
    ap.add_argument("--init", choices=["sam", "imagenet_hiera", "imagenet_hiera_timm", "sam_fresh_decoder", "dinov2_lora",
                                       "sam_trunk"],
                    default="sam",
                    help="imagenet_hiera: no SAM checkpoint; trunk from the ImageNet Hiera-L ported into SAM 2's Hiera, "
                         "the rest random (Dec 17); imagenet_hiera_timm: the ImageNet Hiera-L in its own timm code "
                         "(sodsam/timm_hiera_trunk.py) as the trunk, the rest random")
    ap.add_argument("--hiera-weights", default=None, help="ImageNet Hiera-L safetensors (default in imagenet_hiera)")
    ap.add_argument("--hiera-pos", default=None,
                    help="calibrated position tensors of scripts/nonsam_pos_calib.py (else the least-squares fit)")
    ap.add_argument("--no-dyn-fallback", action="store_true",
                    help="always use the single-mask token 0 (no fallback to the multimask tokens in eval mode)")
    ap.add_argument("--image-only", action="store_true",
                    help="Dec 20 review: SAM sees only the image (whole image, no mask prompt); the SOD map is not used")
    ap.add_argument("--prompt", choices=["soft", "logit_box"], default="soft",
                    help="Dec 22: soft = the paper's first prompt; logit_box = the box prompt (mask_zoom_logit_box)")
    ap.add_argument("--residual", action="store_true",
                    help="Jan 1: output = the SOD map's logit + a gate (starting at 0) times the network's output")
    ap.add_argument("--gate-lr", type=float, default=1e-2, help="--residual: peak learning rate of the gate")
    ap.add_argument("--image-size", type=int, default=1024,
                    help="Dec 24 (reviews dec24f): SAM 2's input size for the non-SAM control (imagenet_hiera_timm only): "
                         "the model is built with model.image_size = this, the predictor's feature sizes and the mask "
                         "prompt (image_size / 4) follow it; 1024 = SAM 2.1 as released")
    args = ap.parse_args()
    global IMAGE_ONLY, PROMPT, MASK_SIZE, RESIDUAL, GATE
    IMAGE_ONLY = args.image_only
    RESIDUAL = args.residual
    assert not (RESIDUAL and IMAGE_ONLY), "--residual needs the SOD map"
    assert not RESIDUAL or args.no_dyn_fallback, "--residual runs use --no-dyn-fallback (one output token for all)"
    PROMPT = args.prompt
    assert args.image_size == 1024 or args.init == "imagenet_hiera_timm", "--image-size is for the non-SAM control"
    assert args.image_size % 32 == 0, "the trunk downsamples by 32"
    MASK_SIZE = args.image_size // 4
    assert not (args.image_only and args.init != "sam"), "--image-only is a SAM-pretrained run"
    assert not (args.image_only and args.prompt != "soft"), "--image-only uses no prompt"
    print(f"image only {IMAGE_ONLY}, prompt {PROMPT}", flush=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.init == "sam":
        runner = SamRunner()
    elif args.init == "sam_fresh_decoder":
        # Dec 25 (review dec25b r3 M3): SAM 2.1's pretrained image encoder, prompt encoder and neck, but the mask decoder
        # re-initialized as SAM 2 builds it without a checkpoint (seeded), so the control separates SAM's pretrained
        # encoder from its pretrained decoder
        assert args.lora_rank > 0 and args.no_dyn_fallback, "the fresh-decoder control: --lora-rank, --no-dyn-fallback"
        runner = SamRunner()
        fresh = SamRunner(checkpoint=None).predictor.model.sam_mask_decoder.state_dict()
        before = {k: v.clone() for k, v in runner.predictor.model.sam_mask_decoder.state_dict().items()}
        runner.predictor.model.sam_mask_decoder.load_state_dict(fresh)
        after = runner.predictor.model.sam_mask_decoder.state_dict()
        n_changed = sum(int(not torch.equal(before[k], after[k])) for k in before)
        assert n_changed > len(before) // 2, ("decoder not re-initialized", n_changed, len(before))
        print(f"fresh mask decoder: {n_changed} of {len(before)} tensors re-initialized", flush=True)
        del fresh, before
        torch.cuda.empty_cache()
    elif args.init == "dinov2_lora":
        # Dec 26 (review dec26 r3 M4 (ii)): DINOv2 ViT-L/14, pretrained without SA-1B, as the trunk of SAM 2's image
        # encoder (sodsam/dinov2_trunk.py), with SAM 2 built without its checkpoint as in the ImageNet control: the
        # pyramid, neck, prompt encoder's mask branch, no_mem_embed and decoder start at random and are trained
        from sodsam.dinov2_trunk import Dinov2Trunk
        assert args.lora_rank > 0 and args.no_dyn_fallback, "the DINOv2 control: --lora-rank, --no-dyn-fallback"
        assert args.image_size == 1024
        runner = SamRunner(checkpoint=None)
        m = runner.predictor.model
        m.image_encoder.trunk = Dinov2Trunk(img_size=m.image_size).to(runner.device)
        assert m.image_encoder.trunk.channel_list == m.image_encoder.neck.backbone_channel_list, (
            m.image_encoder.trunk.channel_list, m.image_encoder.neck.backbone_channel_list)
        print("DINOv2 trunk: " + json.dumps(m.image_encoder.trunk.load_report), flush=True)
    elif args.init == "sam_trunk":
        # Dec 27 (reviews dec27 r3 M5, r5 M5): the like-for-like counterpart of dinov2_lora. SAM 2 is built without its
        # checkpoint exactly as there (seeded), and only the Hiera-L trunk of the image encoder is loaded from SAM 2.1's
        # checkpoint, so the neck, prompt encoder (its mask branch trained), no_mem_embed and decoder start at random
        # and SAM's encoder differs from the DINOv2 network only in its pretrained trunk
        from sodsam.sam_prompting import SAM2_CKPT
        assert args.lora_rank > 0 and args.no_dyn_fallback, "the SAM-trunk control: --lora-rank, --no-dyn-fallback"
        runner = SamRunner(checkpoint=None)
        m = runner.predictor.model
        sd = torch.load(SAM2_CKPT, map_location="cpu", weights_only=True)["model"]
        pre = "image_encoder.trunk."
        trunk_sd = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
        m.image_encoder.trunk.load_state_dict(trunk_sd, strict=True)
        got = m.image_encoder.trunk.state_dict()
        assert len(trunk_sd) > 100 and all(torch.equal(got[k].cpu(), v) for k, v in trunk_sd.items()), "trunk not loaded"
        neck = m.image_encoder.neck.state_dict()
        n_neck = sum(int(torch.equal(neck[k].cpu(), sd["image_encoder.neck." + k])) for k in neck)
        dsd = m.sam_mask_decoder.state_dict()
        n_dec = sum(int(torch.equal(dsd[k].cpu(), sd["sam_mask_decoder." + k])) for k in dsd)
        print(f"SAM trunk: {len(trunk_sd)} tensors loaded from {SAM2_CKPT}; tensors equal to SAM's: neck {n_neck} of "
              f"{len(neck)}, decoder {n_dec} of {len(dsd)} (random init, only constant-initialized ones can match)",
              flush=True)
        assert n_neck < len(neck) // 2 and n_dec < len(dsd) // 2, "neck or decoder not random"
        del sd, trunk_sd, got
    elif args.init == "imagenet_hiera_timm":
        from sodsam.imagenet_hiera import DEFAULT_WEIGHTS
        from sodsam.timm_hiera_trunk import TimmHieraTrunk
        assert args.lora_rank > 0 and args.no_dyn_fallback, "the LoRA control: --lora-rank, --no-dyn-fallback"
        if args.image_size == 1024:
            runner = SamRunner(checkpoint=None)
        else:                       # SamRunner as built, but with SAM 2's model at another input size
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            from sodsam.sam_prompting import SAM2_CFG
            runner = SamRunner.__new__(SamRunner)
            runner.device = "cuda"
            runner.predictor = SAM2ImagePredictor(build_sam2(SAM2_CFG, None, device=runner.device,
                                                             hydra_overrides_extra=[f"++model.image_size={args.image_size}"]))
            s = args.image_size
            runner.predictor._bb_feat_sizes = [(s // 4, s // 4), (s // 8, s // 8), (s // 16, s // 16)]
            assert runner.predictor.model.image_size == s and runner.predictor.model.sam_image_embedding_size == s // 16
            assert runner.predictor._transforms.resolution == s, runner.predictor._transforms.resolution
            print(f"SAM 2 built at image_size {s}, mask prompt {MASK_SIZE}", flush=True)
        m = runner.predictor.model
        m.image_encoder.trunk = TimmHieraTrunk(args.hiera_weights or DEFAULT_WEIGHTS, img_size=m.image_size).to(
            runner.device)
        print("timm ImageNet Hiera trunk: " + json.dumps(m.image_encoder.trunk.load_report), flush=True)
    else:
        from sodsam.imagenet_hiera import DEFAULT_WEIGHTS, load_imagenet_hiera
        assert args.lora_rank > 0 and args.no_dyn_fallback, "imagenet_hiera is the LoRA control: --lora-rank, --no-dyn-fallback"
        runner = SamRunner(checkpoint=None)
        rep = load_imagenet_hiera(runner.predictor.model.image_encoder.trunk, args.hiera_weights or DEFAULT_WEIGHTS,
                                  pos_path=args.hiera_pos)
        print("ImageNet Hiera trunk: " + json.dumps({k: v for k, v in rep.items() if k != "source_unused"})
              + f" unused source tensors {rep['source_unused']}", flush=True)
    model = runner.predictor.model
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dec = model.sam_mask_decoder
    for p in dec.parameters():
        p.requires_grad_(True)
    if args.no_dyn_fallback:
        dec.dynamic_multimask_via_stability = False
    print(f"init {args.init}, dynamic multimask fallback {dec.dynamic_multimask_via_stability}", flush=True)
    lora = add_lora(model, args.lora_rank, args.lora_alpha) if args.lora_rank else []
    extra_mods, extra_par = {}, []
    if args.init not in ("sam", "sam_fresh_decoder"):     # not pretrained any more and on the prompt's path: trained too
        pe = model.sam_prompt_encoder
        extra_mods = {"neck": model.image_encoder.neck, "prompt_enc": pe,
                      "no_mem": torch.nn.ParameterList([model.no_mem_embed])}
        extra_par = (list(model.image_encoder.neck.parameters()) + list(pe.mask_downscaling.parameters())
                     + [model.no_mem_embed])
        if args.init == "dinov2_lora":                  # the random feature pyramid on DINOv2's tokens
            extra_mods["pyr"] = model.image_encoder.trunk.pyr
            extra_par += list(model.image_encoder.trunk.pyr.parameters())
        for p in extra_par:
            p.requires_grad_(True)
        print("trainable parameters: " + json.dumps({
            "mask_decoder": sum(p.numel() for p in dec.parameters()), "lora": sum(p.numel() for p in lora),
            "neck": sum(p.numel() for p in model.image_encoder.neck.parameters()),
            "mask_prompt_branch": sum(p.numel() for p in pe.mask_downscaling.parameters()),
            "no_mem_embed": model.no_mem_embed.numel()}), flush=True)
    n_par = sum(p.numel() for p in dec.parameters()) + sum(p.numel() for p in lora) + sum(p.numel() for p in extra_par)
    ids = data.list_ids(args.train_dataset)[: args.limit or None]
    if args.subset:                                     # fixed random subset, independent of the training seed
        srng = np.random.RandomState(args.subset_seed)
        ids = [ids[j] for j in sorted(srng.choice(len(ids), size=args.subset, replace=False))]
        print(f"training subset: {len(ids)} images of {args.train_dataset} (subset seed {args.subset_seed})")
    steps = args.epochs * (len(ids) // args.accum)
    groups = [{"params": list(dec.parameters()) + extra_par, "lr": args.lr}] + (
        [{"params": lora, "lr": args.lora_lr}] if lora else [])
    if RESIDUAL:
        GATE = torch.nn.Parameter(torch.zeros((), device=runner.device))
        groups.append({"params": [GATE], "lr": args.gate_lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=max(steps, 1),
                                                pct_start=0.1)
    out = Path(__file__).resolve().parents[1] / "results" / "samft"
    out.mkdir(parents=True, exist_ok=True)
    trained = {"dec": dec, **({"lora": torch.nn.ParameterList(lora)} if lora else {}), **extra_mods}
    if RESIDUAL:
        trained["gate"] = torch.nn.ParameterList([GATE])
    snapshot =lambda: {k: copy.deepcopy(m.state_dict()) for k, m in trained.items()}
    if args.eval_only:
        best_state = torch.load(out / f"{args.tag}.pt", map_location="cpu")
        assert set(best_state) == set(trained), (set(best_state), set(trained))
        log, best_f, epochs = [], None, []
        print(f"eval only: loaded {out / f'{args.tag}.pt'}", flush=True)
    else:
        print(f"training {len(ids)} images, decoder parameters {n_par}, {steps} steps", flush=True)
        val0 = {ds: evaluate(runner, args.sod_model, ds) for ds in args.val_datasets}
        best_f = float(np.mean([v["Fmax"] for v in val0.values()]))
        best_state = snapshot()
        log = [{"epoch": -1, "val": val0}]
        print("epoch -1 (zero-shot) val F " + " ".join(f"{d}:{v['Fmax']:.4f}" for d, v in val0.items()), flush=True)
        epochs = range(args.epochs)
    t0 = time.time()
    for ep in epochs:
        dec.train()
        tot, n = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, id_ in enumerate(rng.permutation(ids)):
            img, sod, gt = inputs(args.sod_model, args.train_dataset, id_)
            if rng.random() < 0.5:
                img, sod, gt = (np.ascontiguousarray(a[:, ::-1]) for a in (img, sod, gt))
            logits, crop = forward(runner, img, sod, grad_encoder=bool(lora))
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
              + f" ({time.time() - t0:.0f}s)" + (f" gate {GATE.item():+.4f}" if RESIDUAL else ""), flush=True)
        if f > best_f:
            best_f = f
            best_state = snapshot()
        if args.max_hours and time.time() - t0 > args.max_hours * 3600:
            print(f"stopping after epoch {ep}: {args.max_hours} h passed", flush=True)
            break
    for k, m in trained.items():
        m.load_state_dict(best_state[k])
    dec.eval()
    if not args.eval_only:
        torch.save(best_state, out / f"{args.tag}.pt")
    test = {}
    for ds in args.test_datasets:
        test[ds] = evaluate(runner, args.sod_model, ds, out_tag=args.tag)
        print(f"{ds} {args.tag} F={test[ds]['Fmax']:.4f} MAE={test[ds]['MAE']:.4f}", flush=True)
    import socket
    (out / f"{args.tag}.json").write_text(json.dumps({"args": vars(args), "best_val_F": best_f, "log": log,
                                                      "gpu": torch.cuda.get_device_name(0), "host": socket.gethostname(),
                                                      "torch": torch.__version__, "test": test}, indent=1))
    print("SAMFT_DONE", flush=True)


if __name__ == "__main__":
    main()
