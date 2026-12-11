"""Generic refiners from a tuned binarization of the SOD map (Dec 10 reviews, TVC W4).

Table 3 runs CascadePSP (run_cascadepsp.py) and SAMRefiner (run_samrefiner.py) on the SOD map binarized at 127/255
of its maximum. This script reruns them with the coarse mask taken at the threshold tuned on the tuning images
(refiner_threshold.py, results/dec10/refiners/thresholds.json), and adds SAMRefiner with SAM 2.1 Hiera-L in place
of SAM ViT-H. It does not change the two original scripts; --thr old reproduces their coarse masks exactly (the
check that this script reproduces the maps of Table 3).

  --method cascadepsp     the pip package segmentation-refinement, fast=False, L=900 (sam2 venv)
  --method samrefiner     SAMRefiner (commit 4bb7f95) with SAM ViT-H, default settings (samrefiner venv)
  --method samrefiner21   SAMRefiner's prompts and iterations, with SAM 2.1 Hiera-L as the model (Sam21Shim)
  --thr old | tuned       127/255 of the maximum as the original scripts, or T of thresholds.json (metrics scale)

Writes <OUT_ROOT>/<sod>/<ds>/<method>_<old|tT>/<id>.png (refined mask, at the SOD map's size). Scoring and
bootstraps: rescore_maps.py and bootstrap_ci.py on these maps. --shard i --nshards n splits each dataset's ids.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from sodsam import data, metrics

ROOT = Path(__file__).resolve().parents[1]


def coarse_old_cascadepsp(sod):
    """run_cascadepsp.coarse_mask: 255 * map / max >= 127, as bool (all False for an all-zero map)."""
    if sod.max() == 0:
        return np.zeros(sod.shape, bool)
    return (255.0 * sod / sod.max()) >= 127


def coarse_old_samrefiner(sod):
    """run_samrefiner.py: map / (max + 1e-13) >= 127 / 255, as bool."""
    if sod.max() == 0:
        return np.zeros(sod.shape, bool)
    return sod.astype(np.float64) / (sod.max() + 1e-13) >= 127 / 255


def coarse_tuned(sod, t):
    """refiner_threshold.coarse_mask: the metrics' 0..255 scale (min-max normalized, truncated) >= t."""
    return (metrics._minmax(sod.astype(np.float64)) * 255).astype(np.uint8) >= t


class Sam21Shim:
    """The parts of SAMRefiner's SAM interface that sam_refiner() uses, backed by SAM 2.1.

    sam_refiner() computes its prompts in SAM 1's input frame (longest side resized to 1024, padded at the bottom
    and right): points and boxes scaled by 1024 / longest side, the mask prompt as 256 x 256 logits of the padded
    1024 x 1024 frame. SAM 2.1 resizes the image to 1024 x 1024 without padding. The shim maps the points and boxes
    to that frame (x * 1024 / new_w, y * 1024 / new_h) and crops the valid part of the mask prompt and resizes it to
    256 x 256, then runs SAM2ImagePredictor._predict with multimask output and returns logits at the original size,
    as SAMRefiner's SAM fork does (its forward_with_image_embeddings returns logits, thresholded at 0 by sam_refiner).
    The image embedding that sam_refiner passes around is only used for box expansion when margin > 0 (default 0);
    the shim returns SAM 2.1's 64 x 64 embedding resampled to SAM 1's padded layout for completeness.
    """

    def __init__(self, cfg, ckpt, device="cuda"):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.pred = SAM2ImagePredictor(build_sam2(cfg, ckpt, device=device))
        self.device = torch.device(device)
        self.hw = None

        class _Enc:
            img_size = 1024

            def __call__(enc, x):          # noqa: N805
                return self._embedding()
        self.image_encoder = _Enc()

    def set_image(self, path):
        img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        self.pred.set_image(img)
        self.hw = img.shape[:2]

    def preprocess(self, x):
        return x.float()

    def _new_hw(self):
        h, w = self.hw
        s = 1024 / max(h, w)
        return int(h * s + 0.5), int(w * s + 0.5)       # ResizeLongestSide.get_preprocess_shape

    def _embedding(self):
        e = self.pred._features["image_embed"][-1:].float()     # 1 x 256 x 64 x 64, square frame
        nh, nw = self._new_hw()
        rh, rw = max(1, round(64 * nh / 1024)), max(1, round(64 * nw / 1024))
        e = F.interpolate(e, size=(rh, rw), mode="bilinear", align_corners=False)
        return F.pad(e, (0, 64 - rw, 0, 64 - rh))

    def forward_with_image_embeddings(self, image_embeddings, batched_input, multimask_output):
        assert len(batched_input) == 1
        d = batched_input[0]
        assert tuple(d["original_size"]) == tuple(self.hw), (d["original_size"], self.hw)
        nh, nw = self._new_hw()
        scale = torch.tensor([1024 / nw, 1024 / nh], device=self.device)
        pc = d["point_coords"].float() * scale if "point_coords" in d else None
        pl = d["point_labels"] if "point_labels" in d else None
        bx = (d["boxes"].float().reshape(-1, 2, 2) * scale).reshape(-1, 4) if "boxes" in d else None
        mi = None
        if "mask_inputs" in d:
            m = d["mask_inputs"].float()                       # B x 1 x 256 x 256, padded frame
            ch, cw = int(np.ceil(256 * nh / 1024)), int(np.ceil(256 * nw / 1024))
            mi = F.interpolate(m[:, :, :ch, :cw], size=(256, 256), mode="bilinear", align_corners=False)
        masks, ious, low = self.pred._predict(pc, pl, bx, mi, multimask_output=multimask_output, return_logits=True)
        return [{"masks": masks, "iou_predictions": ious, "low_res_logits": low}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["cascadepsp", "samrefiner", "samrefiner21"])
    ap.add_argument("--sod-model", required=True)
    ap.add_argument("--thr", required=True, choices=["old", "tuned"])
    ap.add_argument("--datasets", nargs="+", default=data.EVAL_DATASETS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--repo", help="SAMRefiner checkout (samrefiner*)")
    ap.add_argument("--ckpt", help="SAM ViT-H checkpoint (samrefiner)")
    ap.add_argument("--sam2-root", help="SAM 2 repository (samrefiner21)")
    ap.add_argument("--max-hours", type=float, default=1.75, help="stop with exit 5 before the job limit")
    args = ap.parse_args()
    t_start = time.time()

    if args.thr == "tuned":
        T = json.loads((ROOT / "results" / "dec10" / "refiners" / "thresholds.json").read_text())[args.sod_model]["threshold"]
        coarse, sub = (lambda s: coarse_tuned(s, T)), f"{args.method}_t{T}"
    else:
        coarse = coarse_old_cascadepsp if args.method == "cascadepsp" else coarse_old_samrefiner
        sub = f"{args.method}_old"
    print(f"method {args.method} sod {args.sod_model} thr {args.thr} -> {sub}", flush=True)

    if args.method == "cascadepsp":
        import segmentation_refinement as refine
        refiner = refine.Refiner(device="cuda:0")
    else:
        torch.set_grad_enabled(False)
        sys.path.insert(0, str(Path(args.repo) / "segment-anything"))
        sys.path.insert(0, args.repo)
        from sam_refiner import sam_refiner
        if args.method == "samrefiner":
            from segment_anything import sam_model_registry
            sam = sam_model_registry["vit_h"](checkpoint=args.ckpt).to("cuda").eval()
        else:
            sys.path.insert(0, args.sam2_root)
            sam = Sam21Shim("configs/sam2.1/sam2.1_hiera_l.yaml",
                            str(Path(args.sam2_root) / "checkpoints" / "sam2.1_hiera_large.pt"))

    for ds in args.datasets:
        out = data.run_dir(args.sod_model, ds, sub)
        out.mkdir(parents=True, exist_ok=True)
        ids = data.list_ids(ds)[:args.limit][args.shard::args.nshards]
        t0, n_empty, n_done = time.time(), 0, 0
        for i in ids:
            if (out / f"{i}.png").exists():
                continue
            if time.time() - t_start > args.max_hours * 3600:
                print(f"time limit reached in {ds}", flush=True)
                sys.exit(5)
            s = data.read_png(data.run_dir(args.sod_model, ds, "sod") / f"{i}.png")
            c = coarse(s)
            img_path = data.image_path(ds, i)
            if not c.any():
                pred, n_empty = s, n_empty + 1
            elif args.method == "cascadepsp":
                img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                pred = np.asarray(refiner.refine(img, c.astype(np.uint8) * 255, fast=False, L=900), dtype=np.uint8)
                if pred.shape != s.shape:
                    raise ValueError(f"{ds}/{i}: CascadePSP output {pred.shape} vs SOD map {s.shape}")
            else:
                h, w = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED).shape[:2]
                if s.shape != (h, w):
                    c = cv2.resize(c.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                if args.method == "samrefiner21":
                    sam.set_image(img_path)
                ref, _, _ = sam_refiner(str(img_path), [c.astype(np.uint8)], sam)
                pred = ref[0].astype(np.uint8) * 255
                if pred.shape != s.shape:
                    pred = cv2.resize(pred, (s.shape[1], s.shape[0]), interpolation=cv2.INTER_NEAREST)
            data.write_png(out / f"{i}.png", pred)
            n_done += 1
        dt = (time.time() - t0) / max(n_done, 1)
        print(f"{args.sod_model} {ds} {sub}: {n_done} written ({len(ids)} in shard), empty {n_empty}, {dt:.2f} s/img",
              flush=True)
    print("REFINERS_DONE", flush=True)


if __name__ == "__main__":
    main()
