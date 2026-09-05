"""Single-document spatial smoothing for the recovered weight field.

For two experts the weight at position ``l`` is ``lambda_l = [a_l, 1 - a_l]``,
so smoothing reduces to smoothing the scalar sequence ``a_l in [0, 1]``.

Two options:

* ``window``: cheap moving-average blend followed by simplex projection
  (the "minimum acceptable" path).
* ``tv``: exact 1-D total-variation proximal operator (fused lasso),

      argmin_a  0.5 * sum_l (a_l - z_l)^2 + tau * sum_l |a_l - a_{l-1}|,

  solved with Condat's direct algorithm (linear time). This is the "better"
  path and gives piecewise-constant weights, which matches prose/code regions.
"""

from __future__ import annotations

import numpy as np


def tv1d_condat(y: np.ndarray, lam: float) -> np.ndarray:
    """Exact 1-D total-variation denoising (Condat 2013), penalty ``lam``.

    Minimizes ``0.5 * ||x - y||^2 + lam * sum |x_{k+1} - x_k|``. Faithful
    translation of Condat's reference C routine ``TV1D_denoise``.
    """
    y = np.asarray(y, dtype=np.float64)
    n = y.size
    x = np.empty(n, dtype=np.float64)
    if n == 0:
        return x
    if lam <= 0.0:
        x[:] = y
        return x

    twolam = 2.0 * lam
    minlam = -lam

    k = 0       # current sample location
    k0 = 0      # beginning of current segment
    umin = lam
    umax = minlam
    vmin = y[0] - lam
    vmax = y[0] + lam
    kplus = 0   # last position where umax == -lambda
    kminus = 0  # last position where umin == lambda

    while True:
        # Right boundary condition.
        while k == n - 1:
            if umin < 0.0:                 # vmin too high -> negative jump
                while True:
                    x[k0] = vmin
                    k0 += 1
                    if k0 > kminus:
                        break
                k = kminus = k0
                vmin = y[k]
                umin = lam
                umax = vmin + lam - vmax
            elif umax > 0.0:               # vmax too low -> positive jump
                while True:
                    x[k0] = vmax
                    k0 += 1
                    if k0 > kplus:
                        break
                k = kplus = k0
                vmax = y[k]
                umax = minlam
                umin = vmax + minlam - vmin
            else:
                vmin += umin / (k - k0 + 1)
                while True:
                    x[k0] = vmin
                    k0 += 1
                    if k0 > k:
                        break
                return x

        umin += y[k + 1] - vmin
        umax += y[k + 1] - vmax
        if umin < minlam:                  # negative jump necessary
            while True:
                x[k0] = vmin
                k0 += 1
                if k0 > kminus:
                    break
            k = kplus = kminus = k0
            vmin = y[k]
            vmax = vmin + twolam
            umin = lam
            umax = minlam
        elif umax > lam:                   # positive jump necessary
            while True:
                x[k0] = vmax
                k0 += 1
                if k0 > kplus:
                    break
            k = kplus = kminus = k0
            vmax = y[k]
            vmin = vmax - twolam
            umin = lam
            umax = minlam
        else:                              # no jump; continue
            k += 1
            if umin >= lam:
                kminus = k
                vmin += (umin - lam) / (kminus - k0 + 1)
                umin = lam
            if umax <= minlam:
                kplus = k
                vmax += (umax + lam) / (kplus - k0 + 1)
                umax = -lam


def smooth_lambda(
    lam: np.ndarray,
    method: str = "tv",
    tau: float = 0.5,
    alpha: float = 0.5,
    window: int = 2,
    **_,
) -> np.ndarray:
    """Smooth a ``[L, E]`` weight field and re-project to the simplex.

    ``method='tv'`` uses the exact fused-lasso prox; ``method='window'``
    uses a moving-average blend; ``method='none'`` is a no-op.

    E == 2 (original behaviour, unchanged): smooth the scalar ``lam[:,0]``
    exactly and set column 1 to its complement.

    E > 2: smooth each column independently with the same operator, clip
    to nonnegative, and renormalize rows. Column-wise TV is not the exact
    prox of TV on the simplex, but each smoothed column stays within the
    convex hull of its inputs, so rows remain near the simplex and the
    renormalization is a small correction.
    """
    lam = np.asarray(lam, dtype=np.float64)
    L, E = lam.shape
    if method == "none":
        return lam

    def _smooth_1d(a: np.ndarray) -> np.ndarray:
        if method == "tv":
            return tv1d_condat(a, tau)
        if method == "window":
            return _moving_blend(a, alpha=alpha, window=window)
        raise ValueError(f"unknown smoothing method: {method}")

    if E == 2:
        a_s = np.clip(_smooth_1d(lam[:, 0]), 0.0, 1.0)
        return np.stack([a_s, 1.0 - a_s], axis=1)

    cols = np.stack([_smooth_1d(lam[:, i]) for i in range(E)], axis=1)
    cols = np.clip(cols, 0.0, None)
    row_sum = cols.sum(axis=1, keepdims=True)
    zero = row_sum[:, 0] <= 1e-12
    if zero.any():
        cols[zero] = 1.0 / E
        row_sum = cols.sum(axis=1, keepdims=True)
    return cols / row_sum


def _moving_blend(a: np.ndarray, alpha: float, window: int) -> np.ndarray:
    """a_l <- (1-alpha) a_l + alpha * mean(a_{l-w:l+w})."""
    L = a.size
    avg = np.empty_like(a)
    for l in range(L):
        lo = max(0, l - window)
        hi = min(L, l + window + 1)
        avg[l] = a[lo:hi].mean()
    return (1.0 - alpha) * a + alpha * avg
