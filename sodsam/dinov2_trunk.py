"""Dec 26 (review dec26 r3 M4 (ii)): a foundation-model encoder pretrained without SA-1B in place of SAM 2.1's image
encoder trunk, for the adapted network's control (scripts/finetune_sam_decoder.py --init dinov2_lora).

DINOv2 ViT-L/14 (timm vit_large_patch14_dinov2.lvd142m, the local safetensors of scripts/dinov2_embed.py) sees SAM's
input (1024 x 1024, ImageNet normalization, which DINOv2 also uses) resized bilinearly to 896 x 896, so that its
64 x 64 patch grid matches SAM's stride-16 embedding grid; timm resamples its position embedding to that grid. A
simple feature pyramid as in ViTDet (Li et al. 2022) turns the last block's patch tokens into the four levels that
SAM 2's FPN neck expects from Hiera-L, widths 144/288/576/1152 at strides 4/8/16/32 of the 1024 px input:
stride 4 by two 2x transposed convolutions (GroupNorm + GELU between), stride 8 by one, stride 16 by a 1x1
convolution, stride 32 by a 2x2 convolution of stride 2. The pyramid starts at random and is trained with the decoder;
DINOv2 itself is frozen except for the LoRA that add_lora puts on the qkv projection of each of its 24 blocks.
"""
import os

import torch
from torch import nn
from torch.nn import functional as F

from sodsam.timm_hiera_trunk import CHANNELS, import_timm

DEFAULT_WEIGHTS = os.environ.get("DINOV2_WEIGHTS",
                                 os.path.expanduser("~/sodsam/weights_nonsam/dinov2_vitl14/model.safetensors"))
VIT_SIZE, PATCH, DIM = 896, 14, 1024


class Dinov2Trunk(nn.Module):
    def __init__(self, weights=DEFAULT_WEIGHTS, img_size=1024, vit_size=VIT_SIZE):
        super().__init__()
        timm = import_timm()
        from safetensors.torch import load_file
        self.img_size, self.vit_size = img_size, vit_size
        self.grid = vit_size // PATCH
        assert self.grid * PATCH == vit_size and self.grid == img_size // 16, (vit_size, img_size)
        self.net = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=True, img_size=vit_size,
                                     pretrained_cfg_overlay=dict(file=os.path.expanduser(weights)), num_classes=0)
        assert self.net.patch_embed.grid_size == (self.grid, self.grid), self.net.patch_embed.grid_size
        assert self.net.embed_dim == DIM and len(self.net.blocks) == 24
        # read back: every tensor except the resampled position embedding holds the source
        sd, own = load_file(os.path.expanduser(weights)), self.net.state_dict()
        same = [k for k in own if k in sd and k != "pos_embed" and own[k].shape == sd[k].shape
                and torch.equal(own[k], sd[k].to(own[k].dtype))]
        n_cmp = sum(1 for k in own if k in sd and k != "pos_embed")
        assert n_cmp > 300 and len(same) == n_cmp, (len(same), n_cmp)
        self.load_report = {"n_tensors_checked": n_cmp, "pos_embed": list(own["pos_embed"].shape),
                            "timm": timm.__version__, "n_params": int(sum(p.numel() for p in self.net.parameters())),
                            "grid": self.grid}
        c4, c8, c16, c32 = CHANNELS
        self.pyr = nn.ModuleDict({
            "s4": nn.Sequential(nn.ConvTranspose2d(DIM, c8, 2, stride=2), nn.GroupNorm(1, c8), nn.GELU(),
                                nn.ConvTranspose2d(c8, c4, 2, stride=2)),
            "s8": nn.ConvTranspose2d(DIM, c8, 2, stride=2),
            "s16": nn.Conv2d(DIM, c16, 1),
            "s32": nn.Conv2d(DIM, c32, 2, stride=2)})
        self.channel_list = CHANNELS[::-1]                  # as SAM 2's Hiera: lowest resolution first

    @property
    def blocks(self):                                       # for add_lora: blk.attn.qkv of every ViT block
        return self.net.blocks

    def tokens(self, x):
        """B x DIM x grid x grid patch tokens of the last block (after the final norm) for SAM's normalized input."""
        assert x.shape[-1] == x.shape[-2] == self.img_size, x.shape
        x = F.interpolate(x, size=(self.vit_size, self.vit_size), mode="bilinear", align_corners=False, antialias=True)
        t = self.net.forward_features(x)[:, self.net.num_prefix_tokens:]
        b, n, d = t.shape
        assert n == self.grid * self.grid and d == DIM, t.shape
        return t.transpose(1, 2).reshape(b, d, self.grid, self.grid)

    def forward(self, x):
        f = self.tokens(x)
        return [self.pyr["s4"](f), self.pyr["s8"](f), self.pyr["s16"](f), self.pyr["s32"](f)]
