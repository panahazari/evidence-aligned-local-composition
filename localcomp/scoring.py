"""DFM NELBO surrogate for ``-log q_i(x)``.

Scientific honesty (carried over from the synthetic experiment):
the discrete-flow expert does not hand us a normalized log-density. The cheapest
faithful relative score is the model's own denoising cross-entropy under the
mask-source path,

    NELBO_i(x)[l] ~ E_t [ CE( model_i(x_t, t)[l], x[l] ) ],   x_t ~ p_t(.|mask, x),

and we treat  ``log q_i(x) ~ -NELBO_i(x)``. This is NOT an exact log-likelihood:
it is a (negative) ELBO surrogate and the per-position term is contextual. We
only ever use it through *differences* between experts / prior vs. posterior,
where additive per-expert constants cancel.

The noising path here uses the **mask** source and the model's own scheduler
(matching how the experts were trained), unlike the uniform-source toy.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .experts.byte_io import MaskSource


def _stratified_times(k: int, device) -> torch.Tensor:
    return (torch.arange(k, device=device) + 0.5) / k


@torch.no_grad()
def per_position_nelbo(
    model,
    x: torch.Tensor,
    scheduler,
    mask_id: int,
    n_time_samples: int,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Per-position NELBO surrogate for clean sequences ``x`` ``[B, L]``.

    Returns ``[B, L]`` = average denoising CE over a stratified time grid,
    using the mask-source two-point path consistent with training.
    """
    model.eval()
    device = x.device
    B, L = x.shape
    source = MaskSource(mask_id=mask_id)
    accum = torch.zeros(B, L, device=device)
    times = _stratified_times(n_time_samples, device).clamp(eps, 1.0 - eps)
    for tk in times:
        t = tk.expand(B)
        x0 = source.sample_like(x)
        # sample_xt keeps data with prob kappa_t, else mask.
        kappa, _ = scheduler(t)
        keep = torch.rand_like(x.float()) < kappa[:, None]
        x_t = torch.where(keep, x, x0)
        logits = model(x_t, t)
        logp = F.log_softmax(logits, dim=-1)
        ce = -logp.gather(-1, x[..., None]).squeeze(-1)  # [B, L]
        accum += ce
    return accum / n_time_samples


@torch.no_grad()
def per_sequence_nelbo(model, x: torch.Tensor, scheduler, mask_id: int, n_time_samples: int) -> torch.Tensor:
    """Mean-per-token NELBO for each sequence, shape ``[B]``."""
    return per_position_nelbo(model, x, scheduler, mask_id, n_time_samples).mean(dim=1)


@torch.no_grad()
def score_experts_per_position(
    models: list,
    x: torch.Tensor,
    scheduler,
    mask_id: int,
    n_time_samples: int,
) -> torch.Tensor:
    """Stack per-position NELBO over experts, averaged over the batch.

    Returns ``[L, E]`` (the position-wise NELBO of each expert on the batch).
    """
    cols = [
        per_position_nelbo(m, x, scheduler, mask_id, n_time_samples).mean(dim=0)
        for m in models
    ]
    return torch.stack(cols, dim=1)  # [L, E]


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
