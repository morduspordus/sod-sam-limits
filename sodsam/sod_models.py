"""SOD models. Each model maps an RGB uint8 image to a uint8 saliency map of the same size.

selfreformer  SelfReformer (Yun & Lin), official code in $SELFREFORMER_ROOT (default
              third_party/SelfReformer) and the authors' DUTS-TR checkpoint best_DUTS-TE.pt; inference as in
              its tester.py.
precomputed   maps produced elsewhere (e.g. Samba, with its official code), read from a directory.
"""
import contextlib
import os
import sys
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

SELFREFORMER_ROOT = Path(os.environ.get("SELFREFORMER_ROOT", "third_party/SelfReformer"))
SELFREFORMER_CKPT = Path(os.environ.get("SELFREFORMER_CKPT",
                                        SELFREFORMER_ROOT / "ckpt" / "from_authors" / "best_DUTS-TE.pt"))


@contextlib.contextmanager
def _cwd(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class SelfReformer:
    name = "selfreformer"

    def __init__(self, ckpt=SELFREFORMER_CKPT, device="cuda", img_size=224):
        sys.path.insert(0, str(SELFREFORMER_ROOT))
        from model.network import Net
        opt = Namespace(transformer=[[2, 1, 512, 3, 49], [2, 1, 320, 3, 196],
                                     [2, 1, 128, 3, 784], [2, 1, 64, 3, 3136]])
        with _cwd(SELFREFORMER_ROOT):  # the encoder loads ./model/pretrain/pvt_v2_b2.pth
            net = Net(opt)
        net.load_state_dict(torch.load(ckpt, map_location="cpu"))
        self.net = net.to(device).eval()
        self.device = device
        self.img_size = img_size
        self.mean = torch.tensor([0.485, 0.458, 0.407], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, img):
        h, w = img.shape[:2]
        x = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float().to(self.device)
        x = (x[None] / 255.0 - self.mean) / self.std
        pred = self.net(x)
        sal = F.pixel_shuffle(pred[-1], 4)
        sal = F.interpolate(sal, (h, w), mode="bilinear", align_corners=False)
        sal = torch.sigmoid(sal).squeeze()
        return (sal * 255.0).cpu().numpy().astype(np.uint8)


class Precomputed:
    """Reads <dir>/<id>.png; used for models that run outside this environment."""
    name = "precomputed"

    def __init__(self, directory):
        self.directory = Path(directory)

    def load(self, id_, shape):
        a = cv2.imread(str(self.directory / (id_ + ".png")), cv2.IMREAD_GRAYSCALE)
        if a is None:
            raise FileNotFoundError(self.directory / (id_ + ".png"))
        if a.shape != shape:
            a = cv2.resize(a, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
        return a


class U2Net:
    """U^2-Net and U^2-Netp (Qin et al., Pattern Recognition 2020), trained on DUTS-TR, from the ONNX export of the
    authors' weights (rembg release v0.0.0, weights/u2net/<name>.onnx). Inference as in the authors' u2net_test.py:
    resize to 320 x 320 (bilinear), divide by the image maximum, normalize with the ImageNet mean and std, take the
    first output (d1, already a sigmoid), min-max normalize it, and resize it back to the image size (bilinear)."""
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, variant="u2net", threads=8):
        import onnxruntime as ort
        self.name = variant
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        path = Path(__file__).resolve().parents[1] / "weights" / "u2net" / f"{variant}.onnx"
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    def __call__(self, img):
        h, w = img.shape[:2]
        x = cv2.resize(img, (320, 320), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        x = x / max(float(x.max()), 1e-6)
        x = (x - self.MEAN) / self.STD
        d1 = self.sess.run(None, {self.inp: x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0, 0]
        d1 = (d1 - d1.min()) / max(float(d1.max() - d1.min()), 1e-8)
        m = cv2.resize(d1, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(np.round(m * 255), 0, 255).astype(np.uint8)


MODELS = {"selfreformer": SelfReformer, "u2net": lambda: U2Net("u2net"), "u2netp": lambda: U2Net("u2netp")}
