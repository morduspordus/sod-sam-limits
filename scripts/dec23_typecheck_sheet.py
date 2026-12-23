"""Dec 23 (review i, major 6): a blind hand check of the "other object" error type on DUT-OMRON for Samba.

Samba's map is binarized at its DUT-OMRON F^max threshold (the one binarization of Table why / suppl_err_scaled), and
each image's type comes from error_robust.classify with the paper's thresholds. 100 images typed "other object" and
100 images of the other types (both drawn with rng(0) among the images with a non-empty ground truth) are shuffled
together, and the sheet hides the type. Each panel shows the image with the ground truth outlined in green and the
Samba mask in red. The rater fills labels.csv, column "label", with
  S  the red mask covers mostly the annotated (green) object, possibly too much or too little of it
  O  the red mask lies mostly on a different object or region than the green one
  B  both: a substantial part on the annotated object and a substantial part elsewhere
  ?  cannot tell
scripts/dec23_typecheck_score.py then compares the labels with the hidden types (key.json).

  python -I scripts/dec23_typecheck_sheet.py
"""
import base64
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import numpy as np
from PIL import Image

from error_robust import PAPER, classify, group_of
from sodsam import data, metrics

ROOT = Path(__file__).resolve().parents[1]
DS, M, N = "DUT-OMRON", "samba", 100
OUT = ROOT / "results" / "dec23_typecheck"


def panel(id_, mask):
    img = data.load_image(DS, id_)
    gt = data.load_gt(DS, id_)
    s = 300 / max(img.shape[:2])
    size = (round(img.shape[1] * s), round(img.shape[0] * s))
    im = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    for m, col in ((gt, (0, 220, 0)), (mask, (255, 0, 0))):
        mm = cv2.resize(m.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(im, cs, -1, col, 2)
    buf = io.BytesIO()
    Image.fromarray(im).save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def main():
    assert metrics.BETA2 == 0.3
    ids = data.list_ids(DS)
    curves = [metrics.f_curve(data.read_png(data.run_dir(M, DS, "sod") / f"{i}.png"), data.load_gt(DS, i)) for i in ids]
    thr = 255 - int(np.argmax(np.mean(curves, axis=0)))
    assert thr == 246, thr                                 # Samba's DUT-OMRON F^max threshold (Table suppl_reach)
    types, masks = {}, {}
    for i in ids:
        gt = data.load_gt(DS, i)
        if not gt.any():
            continue
        s = (metrics._minmax(data.read_png(data.run_dir(M, DS, "sod") / f"{i}.png")) * 255).astype(np.uint8) >= thr
        inter, ss, g = int((s & gt).sum()), int(s.sum()), int(gt.sum())
        r = {"inter": inter, "s": ss, "g": g, "union": ss + g - inter}
        types[i] = group_of(classify(r, PAPER["iou"], PAPER["cont"], PAPER["pw"], PAPER["ext"]))
        masks[i] = s
    other = sorted(i for i, t in types.items() if t == "other object")
    rest = sorted(i for i, t in types.items() if t != "other object" and masks[i].any())
    rng = np.random.default_rng(0)
    pick = list(rng.choice(other, N, replace=False)) + list(rng.choice(rest, N, replace=False))
    order = [pick[k] for k in rng.permutation(len(pick))]
    OUT.mkdir(parents=True, exist_ok=True)
    key = {f"{n + 1:03d}": {"id": i, "type": types[i]} for n, i in enumerate(order)}
    (OUT / "key.json").write_text(json.dumps({"dataset": DS, "model": M, "threshold": thr, "n_other_total": len(other),
                                              "n_typed": len(types), "items": key}, indent=1))
    (OUT / "labels.csv").write_text("item,label\n" + "".join(f"{k},\n" for k in key))
    cells = "".join(f'<figure><img src="data:image/jpeg;base64,{panel(v["id"], masks[v["id"]])}"><figcaption>{k}'
                    f'</figcaption></figure>' for k, v in key.items())
    html = ("<!doctype html><meta charset='utf-8'><title>Error type check</title><style>body{font-family:sans-serif;"
            "margin:16px}figure{display:inline-block;margin:6px;text-align:center}img{max-width:300px;max-height:300px}"
            "figcaption{font-weight:bold}</style><h1>Error type check, DUT-OMRON, Samba (blind)</h1><p>Green: ground "
            "truth. Red: Samba mask at its F<sup>max</sup> threshold. For each numbered panel, write in labels.csv: "
            "S = the red mask covers mostly the annotated object (possibly too much or too little of it); O = it lies "
            "mostly on a different object or region; B = both, a substantial part on each; ? = cannot tell.</p>" + cells)
    (OUT / "sheet.html").write_text(html, encoding="utf-8")
    print(f"{len(types)} images typed, {len(other)} other object; sheet of {len(key)} panels in {OUT}")


if __name__ == "__main__":
    main()
