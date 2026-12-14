"""Per-image color models of the salient object and the background (Dec 14 test, as in GrabCut).

color_llr(img, fg, bg) fits one Gaussian mixture (k = 5 full-covariance components, RGB in [0, 1]) to the
pixels of a foreground mask and one to the pixels of a background mask, and returns the per-pixel log-likelihood
ratio log p(I | fg) - log p(I | bg), clipped to [-CLIP, CLIP]. fusion2's +color / +colagree modifiers add
-g_c * llr to the foreground cost. Plain NumPy (no scikit-learn on the cluster): k-means initialization from a
fixed seed, then EM. Deterministic for a given image and masks.
"""
import numpy as np

K = 5            # components per mixture (GrabCut's choice)
N_MAX = 20000    # pixels sampled per mask for the fit
MIN_PIX = 50     # fewer pixels in a mask: no color model (llr = 0)
REG = 1e-4       # added to every covariance diagonal (RGB in [0, 1])
CLIP = 10.0
KMEANS_IT = 10
EM_IT = 15


def _kmeans(X, k, rng):
    c = X[rng.choice(len(X), k, replace=False)]
    for _ in range(KMEANS_IT):
        a = ((X[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
        for j in range(k):
            if (a == j).any():
                c[j] = X[a == j].mean(0)
    return a


def _comp_logpdf(X, means, covs):
    """(N, k) log N(x | mean_j, cov_j)."""
    d = X.shape[1]
    out = np.empty((len(X), len(means)))
    for j, (m, S) in enumerate(zip(means, covs)):
        L = np.linalg.cholesky(S)
        z = np.linalg.solve(L, (X - m).T)                  # (d, N)
        out[:, j] = -0.5 * (z ** 2).sum(0) - np.log(np.diag(L)).sum() - 0.5 * d * np.log(2 * np.pi)
    return out


def _logsumexp(a):
    m = a.max(1, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(1, keepdims=True)))[:, 0]


def loglik(gmm, X):
    """Per-sample log-likelihood of a mixture (weights, means, covs)."""
    w, means, covs = gmm
    return _logsumexp(_comp_logpdf(X, means, covs) + np.log(w)[None])


def fit_gmm(X, k=K, seed=0):
    """Full-covariance Gaussian mixture of X (N, d): k-means start, EM_IT EM iterations."""
    rng = np.random.default_rng(seed)
    k = max(1, min(k, len(X) // 10))
    d = X.shape[1]
    a = _kmeans(X, k, rng)
    resp = np.zeros((len(X), k))
    resp[np.arange(len(X)), a] = 1.0
    for it in range(EM_IT + 1):
        nk = resp.sum(0) + 1e-10
        w = nk / nk.sum()
        means = (resp.T @ X) / nk[:, None]
        covs = np.empty((k, d, d))
        for j in range(k):
            D = X - means[j]
            covs[j] = (resp[:, j, None] * D).T @ D / nk[j] + REG * np.eye(d)
        if it == EM_IT:
            break
        lp = _comp_logpdf(X, means, covs) + np.log(w)[None]
        resp = np.exp(lp - _logsumexp(lp)[:, None])
    return w, means, covs


def _sample(X, n, rng):
    return X if len(X) <= n else X[rng.choice(len(X), n, replace=False)]


def color_llr(img, fg, bg, seed=0):
    """float32 (H, W) log p(I | fg) - log p(I | bg), clipped; zeros if either mask has < MIN_PIX pixels."""
    fg, bg = np.asarray(fg, bool), np.asarray(bg, bool)
    if fg.sum() < MIN_PIX or bg.sum() < MIN_PIX:
        return np.zeros(fg.shape, np.float32)
    X = img.reshape(-1, 3).astype(np.float64) / 255.0
    rng = np.random.default_rng(seed)
    g_fg = fit_gmm(_sample(X[fg.ravel()], N_MAX, rng), seed=seed)
    g_bg = fit_gmm(_sample(X[bg.ravel()], N_MAX, rng), seed=seed)
    llr = loglik(g_fg, X) - loglik(g_bg, X)
    return np.clip(llr, -CLIP, CLIP).reshape(fg.shape).astype(np.float32)
