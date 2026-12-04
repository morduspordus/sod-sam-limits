"""SAM 3 backend for the paper's prompts, through SAM 3's interactive (SAM-1-task) predictor.

Same interface as sam_prompting.SamRunner (from_mask, from_zoom, ... are inherited); only the model,
set_image and _predict differ. Selected in scripts/run_sam.py with SAM_BACKEND=sam3.
Checkpoint: facebook/sam3 (sam3.pt) from Hugging Face (gated; needs `hf auth login`), or SAM3_CKPT.
"""
import os

import numpy as np
import torch
from PIL import Image

from sodsam.sam_prompting import SamRunner


class Sam3Runner(SamRunner):
    MASK_SIZE = 288   # SAM 3 resizes to 1008 x 1008 (no padding), backbone stride 14: 1008 / 14 * 4

    def __init__(self, checkpoint=os.environ.get("SAM3_CKPT"), device="cuda"):
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model
        self.device = device
        self.model = build_sam3_image_model(device=device, checkpoint_path=checkpoint,
                                            load_from_HF=checkpoint is None, enable_inst_interactivity=True)
        self.processor = Sam3Processor(self.model)
        self.state = None

    def set_image(self, img):
        with torch.inference_mode(), torch.autocast(self.device, dtype=torch.bfloat16):
            self.state = self.processor.set_image(Image.fromarray(np.asarray(img, dtype=np.uint8)))

    def _predict(self, **kw):
        """Masks (bool), scores and mask probabilities (sigmoid of the full-resolution logits)."""
        with torch.inference_mode(), torch.autocast(self.device, dtype=torch.bfloat16):
            logits, scores, _ = self.model.predict_inst(self.state, return_logits=True, **kw)
        logits = np.asarray(logits, dtype=np.float32)
        return logits > 0, np.asarray(scores, dtype=np.float64), 1 / (1 + np.exp(-logits))
