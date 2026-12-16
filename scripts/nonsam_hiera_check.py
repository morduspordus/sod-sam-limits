"""Dec 17 review: check that SAM 2.1's Hiera trunk initialized from the ImageNet Hiera-L (sodsam/imagenet_hiera.py)
holds the ImageNet model. CPU only.

 1. SAM 2.1 (sam2.1_hiera_l.yaml) is built without a checkpoint and its trunk is loaded from the timm weights
    (hiera_large_224.mae_in1k_ft_in1k): every trunk tensor is listed with its source and shape.
 2. Functional check against timm's own Hiera-L (timm 1.0.15 from ~/sodsam/pylib_timm) on real 224 x 224 images:
    (a) with SAM 2's position embedding replaced by the ImageNet model's exact 56 x 56 one, stages 1 and 2 must equal
        timm's (SAM 2's windows of 8 and 4 tokens are Hiera's mask units there; stages 3 and 4 differ by design:
        SAM 2 uses 16- and 8-token windows, zero-padded at 224, where Hiera attends globally);
    (b) with the mapped (split) position embedding; cosine similarity per stage and top-1 agreement of timm's
        ImageNet classifier applied to both stage-4 outputs.
 3. Parameter counts of the trainable sets (LoRA rank 8 + decoder [+ neck, mask-prompt branch, no_mem_embed]).

  python scripts/nonsam_hiera_check.py --images 16 --out results/nonsam_check.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from sodsam import data
from sodsam.imagenet_hiera import DEFAULT_WEIGHTS, load_imagenet_hiera
from sodsam.sam_prompting import SAM2_CFG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--timm-path", default=os.path.expanduser("~/sodsam/pylib_timm"))
    ap.add_argument("--images", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.manual_seed(0)
    from sam2.build_sam import build_sam2
    model = build_sam2(SAM2_CFG, None, device="cpu")
    trunk = model.image_encoder.trunk
    rep = load_imagenet_hiera(trunk, args.weights)
    sd = trunk.state_dict()
    for k, v in sd.items():
        src = k.replace("mlp.layers.0.", "mlp.fc1.").replace("mlp.layers.1.", "mlp.fc2.")
        how = "split of pos_embed (1, 3136, 144)" if k.startswith("pos_embed") else src
        print(f"  {k:32s} {str(tuple(v.shape)):18s} <- {how}")
    print(json.dumps({k: v for k, v in rep.items() if k != "source_unused"}, indent=1))
    print("source tensors not used:", rep["source_unused"])
    assert rep["n_loaded_direct"] + 2 == rep["n_target"] == len(sd)

    sys.path.insert(0, args.timm_path)
    import timm
    print("timm", timm.__version__, timm.__file__)
    ref = timm.create_model("hiera_large_224", pretrained=True,
                            pretrained_cfg_overlay={"file": os.path.expanduser(args.weights)}).eval()
    trunk.eval()
    ids = data.list_ids("ECSSD")[: args.images]
    mean, std = torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    x = torch.stack([(torch.from_numpy(np.array(Image.fromarray(data.load_image("ECSSD", i)).resize(
        (224, 224), Image.BICUBIC))).permute(2, 0, 1).float() / 255 - mean) / std for i in ids])
    out = {"mapping": rep, "images": len(ids)}
    with torch.no_grad():
        r = ref.forward_intermediates(x, indices=4, intermediates_only=True)
        logits_ref = ref(x)
        assert torch.allclose(ref.forward_head(r[3].flatten(2).transpose(1, 2)), logits_ref, atol=1e-4)
        exact = ref.pos_embed.reshape(1, 56, 56, -1)
        orig = trunk._get_pos_embed
        trunk._get_pos_embed = lambda hw: exact
        s_exact = trunk(x)
        trunk._get_pos_embed = orig
        s_split = trunk(x)
        for name, s in (("exact_pos", s_exact), ("split_pos", s_split)):
            res = {}
            for st in range(4):
                a, b = s[st], r[st]
                assert a.shape == b.shape, (name, st, a.shape, b.shape)
                cos = F.cosine_similarity(a.flatten(1), b.flatten(1), dim=1)
                rel = ((a - b).norm() / b.norm()).item()
                res[f"stage{st + 1}"] = {"cos_mean": cos.mean().item(), "cos_min": cos.min().item(), "rel_err": rel}
            lg = ref.forward_head(s[3].flatten(2).transpose(1, 2))
            res["top1_agree_with_timm"] = float((lg.argmax(1) == logits_ref.argmax(1)).float().mean())
            out[name] = res
            print(name, json.dumps(res, indent=1))
    ok = out["exact_pos"]["stage1"]["rel_err"] < 1e-4 and out["exact_pos"]["stage2"]["rel_err"] < 1e-4
    out["stage12_exact_match"] = bool(ok)

    # trainable parameter sets (rank-8 LoRA on every qkv: A r x in, B out x r)
    lora = sum(8 * (b.attn.qkv.in_features + b.attn.qkv.out_features) for b in trunk.blocks)
    dec = sum(p.numel() for p in model.sam_mask_decoder.parameters())
    neck = sum(p.numel() for p in model.image_encoder.neck.parameters())
    mprompt = sum(p.numel() for p in model.sam_prompt_encoder.mask_downscaling.parameters())
    nomem = model.no_mem_embed.numel()
    out["params"] = {"lora_r8": lora, "mask_decoder": dec, "neck": neck, "mask_prompt_branch": mprompt,
                     "no_mem_embed": nomem, "sam_lora_run_total": lora + dec,
                     "nonsam_total": lora + dec + neck + mprompt + nomem,
                     "trunk_total": sum(p.numel() for p in trunk.parameters())}
    print(json.dumps(out["params"], indent=1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    if not ok:
        sys.exit("HIERA_CHECK FAILED: stages 1-2 do not match timm with the exact position embedding")
    print("HIERA_CHECK_OK")


if __name__ == "__main__":
    main()
