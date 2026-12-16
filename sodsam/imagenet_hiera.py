"""Dec 17 review (is the LoRA run's gain due to SAM's pretraining?): initialize the Hiera trunk of SAM 2.1 (Hiera-L:
embed_dim 144, 2 heads, stages 2/6/36/4) from the ImageNet-1k Hiera-L of the same configuration
(timm hiera_large_224.mae_in1k_ft_in1k: MAE pretraining, then supervised ImageNet-1k fine-tuning) instead of SAM.

Every trunk tensor except the position embedding has the same name (up to mlp.layers.{0,1} = mlp.fc{1,2}) and the same
shape in both models, and the same memory layout (qkv output ordered (3, heads, head_dim) in both). The position
embedding differs in form: the ImageNet model learned one absolute embedding P per token of its 56 x 56 grid (224 px
input, stride 4), SAM 2's Hiera uses a 7 x 7 background embedding (bicubically interpolated to the token grid) plus
an 8 x 8 window embedding tiled over it. The two are fitted to P by least squares through exactly that map at the
56 x 56 grid (fit_pos_embed); the fraction of P's variance kept is reported, with that of the simple two-way split
(window means + mean window pattern, split_pos_embed) for comparison.
"""
import torch
import torch.nn.functional as F

DEFAULT_WEIGHTS = "~/sodsam/weights_nonsam/hiera_large_224.mae_in1k_ft_in1k/model.safetensors"


def sam2_pos_operator(grid=56, bg=7, win=8):
    """The linear map of SAM 2's _get_pos_embed at a grid x grid token grid: (grid*grid) x (bg*bg + win*win) matrix,
    columns = bicubic interpolation of each background cell, then the tiling of each window cell."""
    eye = torch.eye(bg * bg, dtype=torch.float64).reshape(bg * bg, 1, bg, bg)
    M = F.interpolate(eye, size=(grid, grid), mode="bicubic").reshape(bg * bg, grid * grid).t()
    eyew = torch.eye(win * win, dtype=torch.float64).reshape(win * win, 1, win, win)
    T = eyew.tile(1, 1, grid // win, grid // win).reshape(win * win, grid * grid).t()
    return torch.cat([M, T], dim=1)


def fit_pos_embed(p, grid=56, bg=7, win=8):
    """p: (1, grid*grid, C) -> pos_embed (1, C, bg, bg), pos_embed_window (1, C, win, win), and a report: the
    least-squares fit of P by SAM 2's own form (bicubic background + tiled window) at the 56 x 56 grid."""
    C = p.shape[2]
    A = sam2_pos_operator(grid, bg, win)
    P = p[0].double()                                              # (grid*grid, C), row-major tokens
    X = torch.linalg.lstsq(A, P, driver="gelsd").solution          # (bg*bg + win*win, C), minimum norm
    pos = X[: bg * bg].t().reshape(1, C, bg, bg)
    pwin = X[bg * bg:].t().reshape(1, C, win, win)
    rec = A @ X
    rep = {"var_kept_lstsq_sam2_form": float(1 - ((P - rec) ** 2).sum() / ((P - P.mean(0)) ** 2).sum())}
    # check against SAM 2's own code path (F.interpolate + tile on the fitted tensors)
    rec2 = F.interpolate(pos.float(), size=(grid, grid), mode="bicubic") + pwin.float().tile(1, 1, grid // win,
                                                                                               grid // win)
    rec2 = rec2[0].permute(1, 2, 0).reshape(grid * grid, C).double()
    rep["operator_vs_sam2_code_maxdiff"] = float((rec2 - rec).abs().max())
    return pos.float(), pwin.float(), rep


def split_pos_embed(p, grid=56, bg=7, win=8):
    """p: (1, grid*grid, C) -> pos_embed (1, C, bg, bg), pos_embed_window (1, C, win, win), and a report."""
    assert bg * win == grid and p.shape[1] == grid * grid, (p.shape, grid, bg, win)
    C = p.shape[2]
    P = p[0].reshape(bg, win, bg, win, C).double()                 # [i, a, j, b, C], token (i*win + a, j*win + b)
    b = P.mean(dim=(1, 3), keepdim=True)                           # [i, 1, j, 1, C]
    w = (P - b).mean(dim=(0, 2), keepdim=True)                     # [1, a, 1, b, C]
    resid = P - b - w
    tot = ((P - P.mean(dim=(0, 1, 2, 3), keepdim=True)) ** 2).sum()
    pos = b[:, 0, :, 0, :].permute(2, 0, 1)[None]                  # (1, C, bg, bg)
    pwin = w[0, :, 0, :, :].permute(2, 0, 1)[None]                 # (1, C, win, win)
    # what SAM 2's _get_pos_embed makes of them at the 56 x 56 grid (bicubic background, tiled windows)
    rec = F.interpolate(pos.float(), size=(grid, grid), mode="bicubic") + pwin.float().tile(1, 1, bg, bg)
    Pg = p[0].reshape(grid, grid, C).permute(2, 0, 1)[None].double()
    tot_g = ((Pg - Pg.mean(dim=(2, 3), keepdim=True)) ** 2).sum()
    rep = {"var_kept_additive": float(1 - (resid ** 2).sum() / tot),
           "var_kept_sam2_bicubic_56": float(1 - ((Pg - rec.double()) ** 2).sum() / tot_g)}
    return pos.float(), pwin.float(), rep


def map_state(src, trunk):
    """SAM 2 trunk state dict built from the timm Hiera state dict `src`; returns (state, report)."""
    tgt = trunk.state_dict()
    out, used, bad = {}, set(), []
    for k, v in tgt.items():
        if k in ("pos_embed", "pos_embed_window"):
            continue
        s = k.replace("mlp.layers.0.", "mlp.fc1.").replace("mlp.layers.1.", "mlp.fc2.")
        if s not in src:
            bad.append(f"{k}: no source tensor {s}")
            continue
        if tuple(src[s].shape) != tuple(v.shape):
            bad.append(f"{k}: shape {tuple(v.shape)} != source {s} {tuple(src[s].shape)}")
            continue
        out[k] = src[s].to(v.dtype)
        used.add(s)
    _, _, prep = split_pos_embed(src["pos_embed"])                # the simple split, for the report only
    pos, pwin, frep = fit_pos_embed(src["pos_embed"])
    prep.update(frep)
    for k, t in (("pos_embed", pos), ("pos_embed_window", pwin)):
        if tuple(t.shape) != tuple(tgt[k].shape):
            bad.append(f"{k}: derived shape {tuple(t.shape)} != {tuple(tgt[k].shape)}")
        out[k] = t
    used.add("pos_embed")
    rep = {"n_target": len(tgt), "n_loaded_direct": len(out) - 2, "derived": ["pos_embed", "pos_embed_window"],
           "source_unused": sorted(set(src) - used), "errors": bad, "pos_embed": prep,
           "n_params_loaded": int(sum(t.numel() for t in out.values()))}
    return out, rep


def load_imagenet_hiera(trunk, path=DEFAULT_WEIGHTS, pos_path=None):
    """Load the ImageNet Hiera into SAM 2's trunk (strict: every trunk tensor set, shapes equal); returns the report.
    Only the classifier head (head.*) of the source may stay unused. pos_path: the two position tensors calibrated by
    scripts/nonsam_pos_calib.py replace the least-squares fit."""
    import os
    from safetensors.torch import load_file
    src = load_file(os.path.expanduser(path))
    state, rep = map_state(src, trunk)
    if pos_path:
        pos = torch.load(os.path.expanduser(pos_path), map_location="cpu")
        assert set(pos) == {"pos_embed", "pos_embed_window"}, set(pos)
        for k, v in pos.items():
            assert v.shape == state[k].shape, (k, v.shape, state[k].shape)
            state[k] = v
        rep["pos_calibrated"] = os.path.expanduser(pos_path)
    if rep["errors"]:
        raise RuntimeError("ImageNet Hiera mapping errors: " + "; ".join(rep["errors"]))
    extra = [k for k in rep["source_unused"] if not k.startswith("head.")]
    if extra:
        raise RuntimeError(f"unused non-head source tensors: {extra}")
    dev = next(trunk.parameters()).device
    missing, unexpected = trunk.load_state_dict({k: v.to(dev) for k, v in state.items()}, strict=True)
    assert not missing and not unexpected, (missing, unexpected)
    for k, v in trunk.state_dict().items():                       # read back: every tensor holds the source values
        assert torch.equal(v.cpu(), state[k].cpu().to(v.dtype)), k
    rep["path"] = os.path.expanduser(path)
    return rep
