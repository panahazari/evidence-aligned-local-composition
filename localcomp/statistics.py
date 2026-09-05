"""Paired statistics for method comparisons.

Every comparison is paired over a stated unit of analysis and, where several
evaluation windows come from the same source document, clustered by that
document: windows from one README or one arXiv paper are not independent, so
resampling windows alone would overstate significance.

Reported per comparison: a cluster bootstrap confidence interval, a two-sided
sign-flip permutation p-value that flips the sign of a whole document at once,
and Cohen's d_z. Defaults are 10,000 resamples with a fixed seed.
"""

from __future__ import annotations

import numpy as np


def paired_stats(a: np.ndarray, b: np.ndarray, n_boot, n_perm, rng):
    """a, b: per-doc metric arrays (aligned). NaNs dropped pairwise."""
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    d = a - b
    n = d.size
    if n == 0:
        return None
    mean = float(d.mean())
    # bootstrap CI
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # sign-flip permutation
    signs = rng.integers(0, 2, size=(n_perm, n)) * 2 - 1
    perm = (d[None, :] * signs).mean(axis=1)
    p = float((np.abs(perm) >= abs(mean)).mean() + 1.0 / n_perm)
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    dz = mean / sd if sd and sd > 0 else float("nan")
    return {
        "n": int(n), "mean_diff": mean,
        "ci_low": float(lo), "ci_high": float(hi),
        "perm_p": min(p, 1.0), "cohen_dz": float(dz),
        "win": int((d > 0).sum()), "tie": int((d == 0).sum()),
        "loss": int((d < 0).sum()),
    }
