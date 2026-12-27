"""Dec 27 (reviews dec27 r3 M2): saliency maps of a VST++-T checkpoint of scripts/vstt_train.py, exactly as the
official RGB_VST/Testing.py computes them (PIL image resized to 224 x 224 bilinear, ImageNet normalization, sigmoid of
the full-resolution saliency output, ToPILImage, resized back to the image bilinear), written as the SOD model
<name>: <SODSAM_OUT>/<name>/<dataset>/sod/<id>.png. --ids restricts a dataset to the ids of a list (the half of DUTS-TR
that a fold model did not see). Existing maps are not overwritten. Run through scripts/dec24_thur_run.py so that the
held-out sets are registered.

  python scripts/dec24_thur_run.py scripts/vstt_infer.py --ckpt ~/sodc/vstt/run_full/RGB_VST.pth --name vstt \
      --datasets DUTS-TE ECSSD
"""
import argparse
import collections
import collections.abc
import sys
import types
from pathlib import Path

collections.Iterable = collections.abc.Iterable
VST = Path.home() / "sodc" / "VST-plusplus" / "RGB_VST"
SWIN = Path.home() / "sodc" / "vstt" / "swin_tiny_patch4_window7_224.pth"
sys.path.insert(0, str(VST))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms  # noqa: E402

import transforms as trans  # noqa: E402  (RGB_VST/transforms.py)
from Models.ImageDepthNet import ImageDepthNet  # noqa: E402
from sodsam import data  # noqa: E402


def build(ckpt):
    net = ImageDepthNet(types.SimpleNamespace(img_size=224, pretrained_model=str(SWIN)))
    sd = torch.load(ckpt, map_location="cpu")
    assert all(k.startswith("module.") for k in sd), "expected a DDP state dict"
    net.load_state_dict({k[7:]: v for k, v in sd.items()}, strict=True)
    return net.cuda().eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--ids", default=None, help="file with one id per line; only these ids (of each dataset)")
    a = ap.parse_args()
    net = build(a.ckpt)
    tf = trans.Compose([trans.Scale((224, 224)), transforms.ToTensor(),
                        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    keep = set(Path(a.ids).read_text().split()) if a.ids else None
    for ds in a.datasets:
        ids = data.list_ids(ds)
        if keep is not None:
            ids = [i for i in ids if i in keep]
        out = data.run_dir(a.name, ds, "sod")
        out.mkdir(parents=True, exist_ok=True)
        n_new = 0
        for id_ in ids:
            p = out / f"{id_}.png"
            if p.exists():
                continue
            img = Image.fromarray(data.load_image(ds, id_))
            w, h = img.size
            with torch.no_grad():
                sal = net(tf(img)[None].cuda())[0][-1]                # outputs_saliency, mask_1_1
            s = F.sigmoid(sal).data.cpu().squeeze(0)
            m = trans.Compose([transforms.ToPILImage(), trans.Scale((w, h))])(s)
            gt = data.load_gt(ds, id_)
            assert m.mode == "L" and np.asarray(m).shape == gt.shape, (ds, id_, m.mode, m.size, gt.shape)
            m.save(p)
            n_new += 1
        n = sum(1 for i in ids if (out / f"{i}.png").exists())
        print(f"{ds}: {n_new} written, {n} of {len(ids)} present", flush=True)
        assert n == len(ids), ds
    print("VSTT_INFER_DONE", a.name, flush=True)


if __name__ == "__main__":
    main()
