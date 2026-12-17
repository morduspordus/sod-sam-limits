"""Dec 17 review: fidelity gate of the timm ImageNet Hiera-L trunk (sodsam/timm_hiera_trunk.py) before any training.

 1. At 224 x 224 on N natural images (DUTS-TR training images, labels unused): the wrapped trunk built at 224, through
    its own head, against the original timm model (timm.create_model(pretrained=True) from the same file): top-1
    agreement >= 0.99 and stage-4 feature cosine >= 0.999 (mean and min reported; gate on the mean, the min reported).
 2. At 1024 (SAM's input): the wrapped trunk built at 1024 has its position embedding equal to timm's
    resample_abs_pos_embed of the original, and stage outputs of widths 144/288/576/1152 at strides 4/8/16/32,
    the same as SAM 2.1's own Hiera-L trunk (built from the config, no checkpoint) on the same input; SAM 2's image
    encoder (neck) runs on it and gives the same backbone_fpn shapes. Informative: top-1 agreement at 1024 (images
    resized to 1024) with the original model at 224.
 3. Trainable parameter counts with LoRA rank 8 on this trunk's qkv.

  python scripts/nonsam_timm_gate.py --images 1024 --out results/nonsam/timm_gate.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from sodsam import data
from sodsam.imagenet_hiera import DEFAULT_WEIGHTS
from sodsam.timm_hiera_trunk import TimmHieraTrunk, import_timm
from sodsam.sam_prompting import SAM2_CFG

MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def load(ds, i, size):
    a = np.array(Image.fromarray(data.load_image(ds, i)).resize((size, size), Image.BICUBIC))
    return (torch.from_numpy(a).permute(2, 0, 1).float() / 255 - MEAN) / STD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--images", type=int, default=1024)
    ap.add_argument("--images-1024", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0)
    timm = import_timm()
    import os
    ref = timm.create_model("hiera_large_224", pretrained=True,
                            pretrained_cfg_overlay={"file": os.path.expanduser(args.weights)}).to(dev).eval()
    w224 = TimmHieraTrunk(args.weights, img_size=224).to(dev).eval()
    ids = data.list_ids("DUTS-TR")
    ids = [ids[j] for j in sorted(np.random.default_rng(0).choice(len(ids), args.images, replace=False))]
    agree, cos, maxdiff = [], [], 0.0
    with torch.no_grad():
        for k in range(0, len(ids), 32):
            x = torch.stack([load("DUTS-TR", i, 224) for i in ids[k:k + 32]]).to(dev)
            lr, lw = ref(x), w224.logits(x)
            r4 = ref.forward_intermediates(x, indices=4, intermediates_only=True)[3]
            s4 = w224(x)[3]
            agree.append((lr.argmax(1) == lw.argmax(1)).float().cpu())
            cos.append(F.cosine_similarity(s4.flatten(1), r4.flatten(1), dim=1).cpu())
            maxdiff = max(maxdiff, float((lr - lw).abs().max()))
    agree, cos = torch.cat(agree), torch.cat(cos)
    out = {"n_images_224": len(ids), "top1_agree_224": float(agree.mean()), "stage4_cos_mean_224": float(cos.mean()),
           "stage4_cos_min_224": float(cos.min()), "logit_maxabsdiff_224": maxdiff, "load_224": w224.load_report}
    print(json.dumps(out, indent=1), flush=True)
    del w224

    from timm.layers import resample_abs_pos_embed
    from safetensors.torch import load_file
    w = TimmHieraTrunk(args.weights, img_size=1024).to(dev).eval()
    pos0 = load_file(os.path.expanduser(args.weights))["pos_embed"]
    pos_ref = resample_abs_pos_embed(pos0, new_size=(256, 256), old_size=(56, 56), num_prefix_tokens=0)
    out["pos_1024_equal_resample"] = bool(torch.equal(w.net.pos_embed.detach().cpu(), pos_ref))
    from sam2.build_sam import build_sam2
    sam = build_sam2(SAM2_CFG, None, device=dev)
    ids2 = ids[: args.images_1024]
    agree2 = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        x = load("DUTS-TR", ids2[0], 1024)[None].to(dev)
        sw, ss = w(x), sam.image_encoder.trunk(x)
        out["stage_shapes_timm_1024"] = [list(t.shape[1:]) for t in sw]
        out["stage_shapes_sam2_1024"] = [list(t.shape[1:]) for t in ss]
        enc_sam = sam.image_encoder(x)
        sam.image_encoder.trunk = w
        enc_w = sam.image_encoder(x)
        out["fpn_shapes_equal"] = [list(a.shape) for a in enc_w["backbone_fpn"]] == \
                                  [list(a.shape) for a in enc_sam["backbone_fpn"]]
        out["fpn_shapes"] = [list(a.shape[1:]) for a in enc_w["backbone_fpn"]]
        for k in range(0, len(ids2), 8):
            xs = torch.stack([load("DUTS-TR", i, 224) for i in ids2[k:k + 8]]).to(dev)
            xl = torch.stack([load("DUTS-TR", i, 1024) for i in ids2[k:k + 8]]).to(dev)
            agree2.append((ref(xs).argmax(1) == w.logits(xl).argmax(1)).float().cpu())
    out["top1_agree_1024_vs_224_informative"] = float(torch.cat(agree2).mean())
    lora = sum(8 * (b.attn.qkv.in_features + b.attn.qkv.out_features) for b in w.blocks)
    out["params"] = {"lora_r8": lora, "mask_decoder": sum(p.numel() for p in sam.sam_mask_decoder.parameters()),
                     "neck": sum(p.numel() for p in sam.image_encoder.neck.parameters()),
                     "mask_prompt_branch": sum(p.numel() for p in sam.sam_prompt_encoder.mask_downscaling.parameters()),
                     "no_mem_embed": sam.no_mem_embed.numel()}
    out["params"]["total_trainable"] = sum(out["params"].values())
    print(json.dumps({k: v for k, v in out.items() if k != "load_224"}, indent=1), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    ok = (out["top1_agree_224"] >= 0.99 and out["stage4_cos_mean_224"] >= 0.999 and out["pos_1024_equal_resample"]
          and out["fpn_shapes_equal"] and out["stage_shapes_timm_1024"] == out["stage_shapes_sam2_1024"]
          and [s[0] for s in out["stage_shapes_timm_1024"]] == [144, 288, 576, 1152])
    if not ok:
        sys.exit("TIMM_GATE FAILED")
    print("TIMM_GATE_OK", flush=True)


if __name__ == "__main__":
    main()
