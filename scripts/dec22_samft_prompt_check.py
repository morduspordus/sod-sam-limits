"""Dec 22: check that finetune_sam_decoder.py's forward pass, with the untuned decoder, reproduces SAM's own single-mask
output for both prompts it supports:
  --prompt soft       against SamRunner.from_zoom(img, sod, multimask=False)                       (the paper's first prompt)
  --prompt logit_box  against SamRunner.from_zoom(img, sod, mode="logit", box=True, multimask=False) (the box prompt)
On the first N images of a benchmark (Samba's maps), inside the zoom-in crop: IoU of the masks (logit > 0) and the mean
absolute difference of the probabilities. Asserted: mean IoU >= 0.99 for each mode against its own reference, and each
mode closer to its own reference than to the other one's (so the box really enters the decoder's prompt).

  python -I scripts/dec22_samft_prompt_check.py --dataset ECSSD --n 30
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parent))
import numpy as np
import torch

import finetune_sam_decoder as fsd
from sodsam import data
from sodsam.sam_prompting import SamRunner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ECSSD")
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()
    runner = SamRunner()
    runner.predictor.model.eval()
    res = {m: {"own": [], "other": [], "pdiff": []} for m in ("soft", "logit_box")}
    for id_ in data.list_ids(args.dataset)[:args.n]:
        img = data.load_image(args.dataset, id_)
        sod = data.read_png(data.run_dir("samba", args.dataset, "sod") / f"{id_}.png")
        refs = {}
        for mode, kw in (("soft", {}), ("logit_box", {"mode": "logit", "box": True})):
            m, _, p = runner.from_zoom(img, sod, multimask=False, **kw)
            refs[mode] = (m[0], p[0])
        for mode in ("soft", "logit_box"):
            fsd.PROMPT = mode
            with torch.no_grad():
                logits, crop = fsd.forward(runner, img, sod)
            pm = torch.sigmoid(logits).float().cpu().numpy()
            if crop is not None:
                X0, Y0, X1, Y1 = crop
                sl = (slice(Y0, Y1), slice(X0, X1))
            else:
                sl = (slice(None), slice(None))
            mine = pm > 0.5
            for key, ref in (("own", mode), ("other", "logit_box" if mode == "soft" else "soft")):
                r = refs[ref][0][sl]
                u = (mine | r).sum()
                res[mode][key].append(float((mine & r).sum() / u) if u else 1.0)
            res[mode]["pdiff"].append(float(np.abs(pm - refs[mode][1][sl]).mean()))
    for mode, r in res.items():
        own, other, pd = np.mean(r["own"]), np.mean(r["other"]), np.mean(r["pdiff"])
        print(f"{mode:9s} IoU with own reference {own:.4f} (min {min(r['own']):.4f}), with the other prompt's "
              f"{other:.4f}, mean |p - p_ref| {pd:.4f}", flush=True)
        assert own >= 0.99, (mode, own)
        assert own > other, (mode, own, other)
    print("prompt check ok")


if __name__ == "__main__":
    main()
