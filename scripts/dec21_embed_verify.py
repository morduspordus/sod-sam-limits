"""Dec 21c: verify the SAM image-embedding cache (output/sam_embed/<ds>/<id>.npy and <id>_f.npy) after a run that was
partly written by a cancelled job. Every expected file must exist and load as a finite float16 array of shape
(256, 64, 64); a file that does not (e.g. truncated when the job was cancelled) is recomputed exactly as sam_embed.py
computes it and overwritten. Exits non-zero if any file is still bad afterwards.

  python -I scripts/dec21_embed_verify.py --datasets DUTS-TR --flip
  python -I scripts/dec21_embed_verify.py --datasets MSOD MSRA-B1K
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from sodsam import data


def ok(p):
    try:
        a = np.load(p)
    except Exception:
        return False
    return a.shape == (256, 64, 64) and a.dtype == np.float16 and bool(np.isfinite(a).all())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--flip", action="store_true")
    args = ap.parse_args()
    bad = []
    for ds in args.datasets:
        out = data.OUT_ROOT / "sam_embed" / ds
        for id_ in data.list_ids(ds):
            for p, flip in [(out / f"{id_}.npy", False)] + ([(out / f"{id_}_f.npy", True)] if args.flip else []):
                if not ok(p):
                    bad.append((ds, id_, p, flip))
    print("files failing the check:", len(bad), [str(b[2]) for b in bad[:10]], flush=True)
    if bad:
        from sam_embed import embedding
        from sodsam.sam_prompting import SamRunner
        sam = SamRunner()
        for ds, id_, p, flip in bad:
            img = data.load_image(ds, id_)
            x = np.ascontiguousarray(img[:, ::-1]) if flip else img
            np.save(p, embedding(sam, x))
            print("recomputed", p, flush=True)
        still = [str(b[2]) for b in bad if not ok(b[2])]
        if still:
            print("still bad:", still)
            sys.exit(5)
    print("verify ok", args.datasets, flush=True)


if __name__ == "__main__":
    main()
