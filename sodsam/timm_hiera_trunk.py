"""Dec 17 review (non-SAM control, faithful version): the ImageNet Hiera-L run in its own (timm) code as the trunk of
SAM 2.1's image encoder.

timm's Hiera (timm 1.0.15, ~/sodsam/pylib_timm; hiera_large_224.mae_in1k_ft_in1k weights) is used unmodified: mask-unit
attention in stages 1-2, global attention in stages 3-4, and its absolute position embedding, resampled from the 56 x 56
grid of the 224 px pretraining to the token grid of SAM's 1024 px input with timm's standard resample_abs_pos_embed
(bicubic, antialias). Its four stage outputs (forward_intermediates, NCHW; widths 144/288/576/1152 at strides
4/8/16/32, the same as SAM 2.1's Hiera-L) are what SAM 2's FPN neck receives, in the trunk's order (stage 1 first).
The classifier head stays in the module (frozen, unused by SAM) only for the fidelity test.
"""
import os
import sys

import torch
from torch import nn

TIMM_PATH = os.path.expanduser("~/sodsam/pylib_timm")
CHANNELS = [144, 288, 576, 1152]


def import_timm(path=TIMM_PATH):
    if "timm" in sys.modules and not sys.modules["timm"].__version__.startswith("1."):
        raise RuntimeError(f"timm {sys.modules['timm'].__version__} already imported; Hiera needs timm >= 1.0")
    if path not in sys.path:
        sys.path.insert(0, path)
    import timm
    assert timm.__version__.startswith("1."), (timm.__version__, timm.__file__)
    return timm


class TimmHieraTrunk(nn.Module):
    def __init__(self, weights, img_size=1024, timm_path=TIMM_PATH):
        super().__init__()
        timm = import_timm(timm_path)
        from safetensors.torch import load_file
        from timm.layers import resample_abs_pos_embed
        self.img_size = img_size
        self.net = timm.create_model("hiera_large_224", pretrained=False, img_size=(img_size, img_size))
        sd = load_file(os.path.expanduser(weights))
        g0, g = 224 // 4, img_size // 4
        assert sd["pos_embed"].shape[1] == g0 * g0, sd["pos_embed"].shape
        if g != g0:
            sd["pos_embed"] = resample_abs_pos_embed(sd["pos_embed"], new_size=(g, g), old_size=(g0, g0),
                                                     num_prefix_tokens=0)
        self.net.load_state_dict(sd, strict=True)
        for k, v in self.net.state_dict().items():          # read back: every tensor holds the (resampled) source
            assert torch.equal(v, sd[k].to(v.dtype)), k
        self.load_report = {"n_tensors": len(sd), "pos_embed_grid": [g0, g], "timm": timm.__version__,
                            "n_params": int(sum(p.numel() for p in self.net.parameters()))}
        self.channel_list = CHANNELS[::-1]                  # as SAM 2's Hiera: lowest resolution first

    @property
    def blocks(self):                                       # for add_lora: blk.attn.qkv of every Hiera block
        return self.net.blocks

    def forward(self, x):
        assert x.shape[-1] == x.shape[-2] == self.img_size, x.shape
        return self.net.forward_intermediates(x, indices=4, intermediates_only=True, output_fmt="NCHW")

    def logits(self, x):
        """ImageNet logits from the stage-4 output with the model's own head (fidelity test only)."""
        s4 = self.forward(x)[3]
        return self.net.forward_head(s4.flatten(2).transpose(1, 2))
