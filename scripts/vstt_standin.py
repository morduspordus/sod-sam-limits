"""Dec 27 (reviews dec27 r3 M2): VST++-T's map as the stand-in for SAM's three masks, so that the DUTS-TR head trained
with it (train_head.py --prompt vstt) tells whether a second SOD architecture's map, out-of-fold on DUTS-TR like
Samba's, opens the room that SAM's masks open.

For DUTS-TR the map is the out-of-fold one (SOD model vstt_oof: each half predicted by the VST++-T trained on the other
half), for every other dataset the map of the VST++-T trained on all of DUTS-TR (vstt), as Samba's own maps are
(samba_oof's test maps are the released Samba's). Each of the three mask slots gets the same map:
  <id>_k_p.png   the map (uint8), the stand-in of SAM's probability map, k = 1, 2, 3
  <id>_k.png     the map >= 128 (0/255), the stand-in of SAM's mask
in <SODSAM_OUT>/samba_oof/<ds>/sam_vstt. An existing sam_vstt directory is refused. Also prints each source's F^max
(beta^2 = 0.3) on every dataset, with Samba's for comparison, as a sanity check of the trained VST++-T.

  python scripts/dec24_thur_run.py scripts/vstt_standin.py --datasets DUTS-TR MSOD ... --workers 8
"""
import argparse
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from sodsam import data, metrics  # noqa: E402


def one(id_, ds, src, dst):
    m = data.read_png(data.run_dir(src, ds, "sod") / f"{id_}.png")
    gt = data.load_gt(ds, id_)
    assert m.dtype == np.uint8 and m.ndim == 2 and m.shape == gt.shape, (ds, id_, m.dtype, m.shape, gt.shape)
    b = ((m >= 128).astype(np.uint8) * 255)
    for k in (1, 2, 3):
        Image.fromarray(m).save(dst / f"{id_}_{k}_p.png")
        Image.fromarray(b).save(dst / f"{id_}_{k}.png")
    sam = data.read_png(data.run_dir("samba_oof", ds, "sod") / f"{id_}.png")
    return metrics.f_curve(m, gt), metrics.f_curve(sam, gt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    assert metrics.BETA2 == 0.3
    with Pool(a.workers) as pool:
        for ds in a.datasets:
            src = "vstt_oof" if ds == "DUTS-TR" else "vstt"
            ids = data.list_ids(ds)
            dst = data.run_dir("samba_oof", ds, "sam_vstt")
            assert not dst.exists(), f"exists {dst}"
            dst.mkdir(parents=True)
            C = pool.map(partial(one, ds=ds, src=src, dst=dst), ids, chunksize=16)
            fv = np.mean([c[0] for c in C], 0).max()
            fs = np.mean([c[1] for c in C], 0).max()
            n = sum(1 for p in dst.iterdir() if p.name.endswith("_3_p.png"))
            print(f"{ds}: {len(ids)} images, {n} stand-ins; F^max {src} {fv:.4f}, samba_oof {fs:.4f}", flush=True)
            assert n == len(ids), ds
    print("VSTT_STANDIN_DONE", flush=True)


if __name__ == "__main__":
    main()
