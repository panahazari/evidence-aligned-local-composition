"""Baselines, implemented at arm's length from the method.

The distinction that matters here is whether a baseline is optimized on its own
terms or derived from our own output.

``optimise_global`` is the independent global weight: it starts uniform and, at
every iteration, draws its own prior and posterior particles *under its own
current global weight*, forms its own gradient and takes its own step. It shares
the iteration count, particle count and step size with the local field, so the
two get the same budget. Nothing about the local field enters it.

``score_vertices`` selects the best single expert by scoring each simplex vertex
with particles drawn under that vertex alone. It is an own-posterior denoising
score selector, not a marginal-evidence estimator: it omits the free-energy and
posterior-entropy terms.

``grid_check`` validates a recovered global scalar against a dense one-dimensional
sweep of the same objective. A broken update rule fails it.

For the derived references (a field average, or a global weight whose gradient
comes from local-field particles) see ``fields`` and ``evidence``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# Particle drawing and scoring are shared with the method itself, so a baseline
# and the local field always see the same sampler and the same energy estimator.
# Both honour ``--particle-chunk``; without it they are plain single calls.
from .evidence import draw_particles as _decorrupt, score_particles as _nelbo


def gradient_at(w, c, m, composed, lms, path, source, a, dev, it):
    """Posterior-minus-prior gradient at the field `w`, with particles drawn at `w`.

    This is the one line that differs from the reported baseline: the particles are
    sampled under the field being evaluated, not under the local field.
    """
    rep = c.repeat(a.particles, 1)
    rep_mask = m.repeat(a.particles, 1)
    post = _decorrupt(composed, rep, rep_mask, source, path, w, a, dev)
    prior = _decorrupt(composed, rep, torch.ones_like(rep_mask), source, path, w, a, dev)
    gaps, post_means = [], []
    for lm in lms:
        n_post = _nelbo(lm, post, path, source, a, a.seed + it)
        n_prior = _nelbo(lm, prior, path, source, a, a.seed + it)
        gaps.append(n_prior.mean(0) - n_post.mean(0))
        post_means.append(float(n_post.mean()))
    return torch.stack(gaps, -1), post_means            # [L, E], [E]


def optimise_global(c, m, composed, lms, path, source, a, dev, L, E):
    """Constrained global field lambda_ell = lambda, optimised on its own."""
    g = torch.full((E,), 1.0 / E, device=dev)
    for it in range(a.iters):
        w = g.view(1, E).expand(L, E).contiguous()       # its own current field
        grad, _ = gradient_at(w, c, m, composed, lms, path, source, a, dev, it)
        g = g * torch.exp(a.eta * grad.mean(0))          # pooled over positions
        g = g / g.sum().clamp_min(1e-8)
    return g


def score_vertices(c, m, composed, lms, path, source, a, dev, L, E):
    """Score each single expert with particles drawn under that expert alone."""
    scores = []
    for i in range(E):
        w = F.one_hot(torch.full((L,), i, device=dev), E).float()
        rep = c.repeat(a.particles, 1)
        rep_mask = m.repeat(a.particles, 1)
        post = _decorrupt(composed, rep, rep_mask, source, path, w, a, dev)
        scores.append(float(_nelbo(lms[i], post, path, source, a, a.seed).mean()))
    return scores


def grid_check(c, m, composed, lms, path, source, a, dev, L, n=21):
    """Dense 1-D sweep of the same objective (two experts only)."""
    out = []
    for k in range(n):
        lam = k / (n - 1)
        w = torch.tensor([lam, 1.0 - lam], device=dev).view(1, 2).expand(L, 2).contiguous()
        rep = c.repeat(a.particles, 1)
        rep_mask = m.repeat(a.particles, 1)
        post = _decorrupt(composed, rep, rep_mask, source, path, w, a, dev)
        # Composed posterior energy under this global weight: lower is better.
        e = sum(lam_i * float(_nelbo(lm, post, path, source, a, a.seed).mean())
                for lam_i, lm in zip((lam, 1.0 - lam), lms))
        out.append((lam, -e))
    return {"grid": out, "argmax_lambda": max(out, key=lambda t: t[1])[0]}
