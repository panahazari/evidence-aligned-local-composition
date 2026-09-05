"""Discrete Flow Matching path and velocity utilities.

This file implements the main equations needed by the repo.

Simple conditional path:

    p_t(x^i | x0, x1)
      = (1-kappa_t) delta_{x0^i}(x^i)
        + kappa_t delta_{x1^i}(x^i).

For text, we usually take x0 to be the all-mask sequence.

The model learns the denoiser/posterior p_theta(x1^i | X_t, t).
Then Eq. 24-style velocity/jump rate is

    u_t^i(x, z)
      = d_kappa_t/(1-kappa_t) * [p_theta(x | z,t) - delta_z(x)].

For CTMC sampling, off-diagonal rates must be nonnegative. Therefore from a
current token z, the jump rate to token x != z is

    rate(x != z) = d_kappa_t/(1-kappa_t) * p_theta(x | z,t).

The diagonal part is implicit because it only represents staying/leaving mass.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class MaskSource:
    """Source distribution p0 = delta_all_mask.

    x0 is deterministic: every token is [MASK].
    """

    def __init__(self, mask_id: int):
        self.mask_id = int(mask_id)

    def sample_like(self, x1: torch.Tensor) -> torch.Tensor:
        return torch.full_like(x1, fill_value=self.mask_id)

    def sample(self, shape: tuple[int, int], device: torch.device | str) -> torch.Tensor:
        return torch.full(shape, fill_value=self.mask_id, dtype=torch.long, device=device)


@torch.no_grad()
def sample_xt(x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor, scheduler) -> torch.Tensor:
    """Sample X_t from the two-point conditional path.

    For each position i:
      X_t^i = x1^i with probability kappa_t
      X_t^i = x0^i with probability 1-kappa_t

    Args:
        x0: source tokens, shape [B, L]
        x1: clean/data tokens, shape [B, L]
        t: time, shape [B]
        scheduler: returns kappa_t and dot{kappa}_t
    """
    kappa, _ = scheduler(t)
    keep_data = torch.rand_like(x1.float()) < kappa[:, None]
    return torch.where(keep_data, x1, x0)


def denoising_loss(
    logits: torch.Tensor,
    x1: torch.Tensor,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cross-entropy loss for p_theta(x1^i | X_t,t).

    logits: [B, L, V]
    x1:     [B, L]
    weight: [B] per-sample scalar, typically dot_kappa/(1-kappa).
            Implements the correct DFM NELBO when passed; plain mean CE otherwise.
    """
    B, L = x1.shape
    ce = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), x1.reshape(-1), reduction="none"
    ).reshape(B, L).mean(-1)  # [B]
    if weight is not None:
        return (weight * ce).mean()
    return ce.mean()


def posterior_to_offdiag_rates(
    probs: torch.Tensor,
    x_t: torch.Tensor,
    t: torch.Tensor,
    scheduler,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Convert posterior probabilities into off-diagonal CTMC jump rates.

    Eq. 24 says:

        u_t^i(x,z) = c_t [p_theta(x|z,t) - delta_z(x)],
        c_t = dot{kappa}_t/(1-kappa_t).

    For actual sampling, we only need off-diagonal rates x != z:

        rate(x != z) = c_t p_theta(x|z,t),
        rate(x == z) = 0.

    Args:
        probs: posterior p_theta(. | x_t,t), shape [B, L, V]
        x_t: current tokens z, shape [B, L]
        t: shape [B]
        scheduler: kappa scheduler
        temperature: optional probability sharpening/flattening
    """
    if temperature != 1.0:
        # Temperature on probabilities without logits: use log-prob rescaling.
        probs = torch.softmax(torch.log(probs.clamp_min(1e-20)) / temperature, dim=-1)

    kappa, d_kappa = scheduler(t)
    c = d_kappa / (1.0 - kappa).clamp_min(1e-8)  # [B]
    rates = c[:, None, None] * probs

    # Remove self-jump rate. The diagonal term in u is not sampled as a jump.
    rates.scatter_(dim=-1, index=x_t[..., None], value=0.0)
    return rates
