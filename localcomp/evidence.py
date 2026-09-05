"""Evidence-aligned recovery of the composition field.

For the normalized sequence energy model Q_lambda, the gradient of the log
marginal likelihood of the observation is exactly a posterior-minus-prior
difference of local expert energies:

    d log p_lambda(y) / d lambda_{l,i}
        = E_{Q_lambda(.|y)}[phi_{i,l}(x)] - E_{Q_lambda}[phi_{i,l}(x)]

``recover_field`` implements the deployed estimator for that update. It differs
from the exact gradient in four ways, all of them deliberate and none of them
controlled: the energies are finite-sample denoising scores, the schedule weight
is dropped, revealed positions are scored, and the two expectations come from a
composed-logit sampler that is not known to target Q_lambda. This is why the
method is called evidence-aligned rather than evidence-maximizing.

The update itself is exponentiated gradient, which keeps each row on the simplex
without an explicit projection, followed by a smoothing step across positions.

A global weight is tracked alongside the local field for reference. Note that it
takes its gradient from particles drawn under the *local* field, so it is not an
independently optimized competitor; for that see ``baselines.optimise_global``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .composition import decorrupt
from .energies import per_position_nelbo


def _particle_chunk(a) -> int:
    """Sub-batch size for particle evaluation; 0 or absent means no chunking."""
    return int(getattr(a, "particle_chunk", 0) or 0)


def draw_particles(composed, rep, rep_mask, source, path, w, a, dev):
    """``decorrupt``, optionally in particle sub-batches so it fits a small card.

    The particle budget is unchanged: with ``--particle-chunk k`` the same
    ``a.particles`` draws are made, k at a time, and concatenated. Only peak
    activation memory differs. At 24 particles the sampler holds ``[B, L, |V|]``
    observation-bias, logit and float64 categorical tensors at once, which needs
    more than a 16GB card has left after two 1.3B experts (9.9GiB of fp32
    weights). ``k <= 0`` is a single call, identical to calling ``decorrupt``.
    """
    k = _particle_chunk(a)
    B = rep.shape[0]
    if k <= 0 or k >= B:
        return decorrupt(composed, rep, rep_mask, source, path, w,
                         sampling_steps=a.sampler_steps, device=dev).samples
    outs = []
    for lo in range(0, B, k):
        hi = min(lo + k, B)
        outs.append(decorrupt(composed, rep[lo:hi], rep_mask[lo:hi], source, path, w,
                              sampling_steps=a.sampler_steps, device=dev).samples)
    return torch.cat(outs, 0)


def score_particles(lm, x, path, source, a, seed):
    """``per_position_nelbo``, optionally in particle sub-batches.

    Faithful to ``per_position_nelbo``: the K stratified times are drawn once from
    the seeded stream and shared across every particle, exactly as the unchunked
    version shares one tval per k across the batch. Each sub-batch draws its own
    source noise, so chunking does not reuse a noise pattern across chunks.
    ``k <= 0`` is a single call, identical to ``per_position_nelbo``.
    """
    k = _particle_chunk(a)
    B, L = x.shape
    if k <= 0 or k >= B:
        return per_position_nelbo(lm, x, path, source, a.k_time, seed=seed)
    torch.manual_seed(seed)
    tvals = []
    for j in range(a.k_time):
        tv = (j + float(torch.rand(()))) / a.k_time
        tvals.append(min(max(tv, 1e-3), 1 - 1e-3))
    acc = torch.zeros(B, L, device=x.device)
    for lo in range(0, B, k):
        hi = min(lo + k, B)
        xb = x[lo:hi]
        for tv in tvals:
            t = torch.full((hi - lo,), tv, device=x.device)
            x0 = source.sample_like(xb)
            x_t = path.sample(t=t, x_0=x0, x_1=xb).x_t
            with torch.autocast("cuda", torch.float16):
                logits = lm(x_t, t)
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                                 xb.reshape(-1), reduction="none").view(hi - lo, L)
            acc[lo:hi] += ce
            del logits, ce, x_t, x0
    return acc / a.k_time


def smooth(w, strength, width):
    """TV-style neighbor averaging on a [L, E] field, then renormalize."""
    if strength <= 0:
        return w
    pad = w.T.unsqueeze(0)                              # [1, E, L]
    kernel = torch.ones(1, 1, 2 * width + 1, device=w.device) / (2 * width + 1)
    sm = F.conv1d(pad, kernel.expand(w.shape[1], 1, -1),
                  padding=width, groups=w.shape[1])[0].T
    w = (1 - strength) * w + strength * sm
    return w / w.sum(-1, keepdim=True).clamp_min(1e-8)


def recover_field(y_obs, mask, composed, lms, path, source, a, dev):
    """EG ascent on the per-position evidence gradient. Returns [L, 2] field
    and the last posterior particle scores (for best-single selection)."""
    L = y_obs.shape[1]
    E = len(lms)
    w = torch.full((L, E), 1.0 / E, device=dev)
    g_scalar = torch.full((E,), 1.0 / E, device=dev)   # global variant
    post_means = None
    for it in range(a.iters):
        rep = y_obs.repeat(a.particles, 1)
        rep_mask = mask.repeat(a.particles, 1)
        post = draw_particles(composed, rep, rep_mask, source, path, w, a, dev)
        prior = draw_particles(composed, rep, torch.ones_like(rep_mask), source,
                               path, w, a, dev)
        gaps = []
        post_means = []
        for lm in lms:
            n_post = score_particles(lm, post, path, source, a, a.seed + it)
            n_prior = score_particles(lm, prior, path, source, a, a.seed + it)
            gaps.append(n_prior.mean(0) - n_post.mean(0))   # [L]
            post_means.append(float(n_post.mean()))
        g = torch.stack(gaps, -1)                            # [L, E]
        w = w * torch.exp(a.eta * g)
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-8)
        w = smooth(w, a.tv, a.tv_width)
        g_scalar = g_scalar * torch.exp(a.eta * g.mean(0))
        g_scalar = g_scalar / g_scalar.sum().clamp_min(1e-8)
    return w, g_scalar, post_means
