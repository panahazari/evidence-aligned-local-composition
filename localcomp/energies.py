"""Local expert energies from denoising losses.

The evidence gradient needs a per-position energy phi_{i,l}(x): expert i's
contribution to the log score of position l in sequence x. Flow-matching models
do not expose normalized sequence densities, so we score a candidate sequence
with the expert's own denoising loss instead.

For a mask-source expert the schedule-weighted population loss upper-bounds the
sequence negative log likelihood, and at the population optimum it equals the
order-averaged conditional log score, which sums over positions to -log q_i(x).
The quantity computed here drops the schedule weight and uses K sampled times,
so we call it a denoising score rather than a NELBO. It is a surrogate for the
energy, not a likelihood bound.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def per_position_nelbo(lm, x, path, source, K, seed):
    """Per-position denoising loss ~ -log q(x_l | context), [B, L]."""
    B, L = x.shape
    acc = torch.zeros(B, L, device=x.device)
    torch.manual_seed(seed)
    for k in range(K):
        tval = (k + float(torch.rand(()))) / K
        tval = min(max(tval, 1e-3), 1 - 1e-3)
        t = torch.full((B,), tval, device=x.device)
        x0 = source.sample_like(x)
        x_t = path.sample(t=t, x_0=x0, x_1=x).x_t
        with torch.autocast("cuda", torch.float16):
            logits = lm(x_t, t)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                             x.reshape(-1), reduction="none").view(B, L)
        acc += ce
    return acc / K
