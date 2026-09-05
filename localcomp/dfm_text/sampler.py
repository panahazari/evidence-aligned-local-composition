"""CTMC / discrete Euler sampler for DFM.

At each time step, the model predicts p_theta(x1 | x_t,t). We convert it into
jump rates using Eq. 24 and simulate one Euler step of the Markov chain.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .path import posterior_to_offdiag_rates


@torch.no_grad()
def discrete_euler_sample(
    model,
    x_init: torch.Tensor,
    scheduler,
    steps: int = 256,
    temperature: float = 1.0,
    eps: float = 1e-4,
    clamp_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample from p1 by simulating the learned CTMC from t=0 to t=1-eps.

    Args:
        model: returns logits [B,L,V]
        x_init: starting tokens from source p0, usually all mask, [B,L]
        scheduler: kappa scheduler
        steps: number of Euler steps
        temperature: posterior temperature
        eps: avoid t=1 singularity in dot{kappa}/(1-kappa)
        clamp_mask: optional bool [B,L], True means keep token fixed.
    """
    x = x_init.clone()
    device = x.device
    bsz = x.size(0)

    if clamp_mask is not None:
        clamp_values = x.clone()

    # Uniform grid [eps, 1-eps] so every step stays inside the scheduler's valid range.
    t_grid = torch.linspace(eps, 1.0 - eps, steps + 1, device=device)

    for n in range(steps):
        t0, t1 = t_grid[n], t_grid[n + 1]
        dt = t1 - t0
        t = torch.full((bsz,), float(t0), device=device)

        logits = model(x, t)
        probs = F.softmax(logits, dim=-1)
        rates = posterior_to_offdiag_rates(probs, x, t, scheduler, temperature)

        # Total leaving intensity lambda(z) = sum_{x != z} rate(x,z).
        intensity = rates.sum(dim=-1)  # [B,L]

        # Exact no-jump probability for a constant-rate interval:
        # P(jump during dt) = 1 - exp(-dt * lambda).
        jump_prob = 1.0 - torch.exp(-dt * intensity)
        do_jump = torch.rand_like(jump_prob) < jump_prob

        # If a jump happens, choose destination proportional to off-diagonal rates.
        safe_rates = rates / intensity.clamp_min(1e-20)[..., None]
        new_x = torch.distributions.Categorical(probs=safe_rates).sample()
        x = torch.where(do_jump, new_x, x)

        if clamp_mask is not None:
            x = torch.where(clamp_mask, clamp_values, x)

    return x
