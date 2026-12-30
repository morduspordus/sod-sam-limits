"""Dec 30 (CVIU review dec30a r03, item 7): image-resampling weights for the paired bootstraps, with THUR15K's five
keyword categories (ids <Category>_<number>) taken into account.

  iid      images with replacement, exactly the draws the scripts made before (np.bincount(rng.integers(0, n, n)) / n),
           so an iid run reproduces every earlier output
  strata   on THUR15K, images with replacement within each category (each category keeps its size)
  cluster  on THUR15K, the five categories with replacement, all images of each drawn category (weights normalized by
           the number of images drawn); with five clusters its intervals are crude
On any other set, strata and cluster fall back to iid, with the same draws as before.
"""
import numpy as np

MODES = ("iid", "strata", "cluster")


def category(id_):
    return id_.split("_")[0]


def categories(ids):
    """Sorted category names and, for each, the positions of its ids in `ids`."""
    cats = np.array([category(i) for i in ids])
    names = sorted(set(cats.tolist()))
    return names, [np.flatnonzero(cats == c) for c in names]


def sampler(ids, mode, ds):
    """A function rng -> weights over the n images (summing to 1)."""
    assert mode in MODES, mode
    n = len(ids)

    def iid(rng):
        return np.bincount(rng.integers(0, n, size=n), minlength=n) / n

    if mode == "iid" or not ds.startswith("THUR15K"):
        return iid
    _, groups = categories(ids)

    if mode == "strata":
        def strata(rng):
            idx = np.concatenate([g[rng.integers(0, len(g), size=len(g))] for g in groups])
            return np.bincount(idx, minlength=n) / n
        return strata

    def cluster(rng):
        pick = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[k] for k in pick])
        return np.bincount(idx, minlength=n) / len(idx)
    return cluster


if __name__ == "__main__":
    # self-test: iid matches the old draws; strata keeps category sizes; cluster draws whole categories; weights sum to 1
    ids = [f"{c}_{k}" for c, m in (("A", 7), ("B", 3), ("C", 5)) for k in range(m)]
    n = len(ids)
    r1, r2 = np.random.default_rng(0), np.random.default_rng(0)
    f = sampler(ids, "iid", "THUR15K")
    for _ in range(5):
        assert np.array_equal(f(r1), np.bincount(r2.integers(0, n, size=n), minlength=n) / n)
    assert sampler(ids, "strata", "HRSOD-TE-1k").__name__ == "iid"
    names, groups = categories(ids)
    rng = np.random.default_rng(1)
    s = sampler(ids, "strata", "THUR15K")
    for _ in range(50):
        w = s(rng)
        assert abs(w.sum() - 1) < 1e-12
        for g in groups:
            assert abs(w[g].sum() * n - len(g)) < 1e-9
    c = sampler(ids, "cluster", "THUR15K")
    for _ in range(50):
        w = c(rng)
        assert abs(w.sum() - 1) < 1e-12
        for g in groups:  # a category is drawn whole or not at all: equal weights within it
            assert np.allclose(w[g], w[g][0])
    print("boot_weights self-test OK", names)
