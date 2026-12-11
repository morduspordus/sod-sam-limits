"""tune2.py with a wider initial search box (reviews Dec 10, TVC W4: tuned vote parameters near the box edge).

Runs tune2.main() unchanged, except that every range of fusion2.param_ranges is widened by --box-scale:
the upper bound of a parameter whose lower bound is 0 or positive is moved to lo + s * (hi - lo) (lower bound
kept, so a, b, lam stay >= 0 and sigma >= 1), a range with a negative lower bound and upper bound 0 (c_neg) gets
the lower bound s * lo, and a range around 0 (d) is scaled at both ends. The result goes to
results/tune2_wide/x<scale>/ under tune2's file name, so the paper's results/tune2 files are never touched.
--box-scale 1 reproduces tune2.py exactly (the code check).

  python scripts/tune2_wide.py --box-scale 3 --sod-model samba --prompt mask_zoom \
      --datasets MSOD MSRA-B1K MSRA-B4K --unary linear --pairwise paper --output binary --tune-half all \
      --n-random 300 --rounds 2 --n-refine 80 --seed 0 --workers 48
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tune2  # noqa: E402


def widen(ranges, s):
    out = {}
    for k, (lo, hi) in ranges.items():
        if lo >= 0:
            out[k] = (lo, lo + s * (hi - lo))
        elif hi <= 0:
            out[k] = (s * lo, hi)
        else:
            out[k] = (s * lo, s * hi)
    return out


def main():
    argv = sys.argv[1:]
    i = argv.index("--box-scale")
    s = float(argv[i + 1])
    del argv[i:i + 2]
    orig = tune2.param_ranges

    def param_ranges(*a, **kw):
        r = widen(orig(*a, **kw), s)
        print("search box:", r, flush=True)
        return r

    tune2.param_ranges = param_ranges
    tune2.RESULTS = tune2.RESULTS.parent / "tune2_wide" / f"x{s:g}"
    sys.argv = [sys.argv[0]] + argv
    tune2.main()


if __name__ == "__main__":
    main()
