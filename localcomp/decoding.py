"""Decoders.

Once the field is inferred, masked tokens are filled from the composed logits
h_lambda(z,t)_{l,v} = sum_i lambda_{l,i} h_i(z,t)_{l,v}. Visible tokens are
copied unchanged.

The one-step decoder takes the per-position argmax at a single time, so it
returns per-position modes rather than a joint posterior mode. The iterative
decoder revisits positions over several denoising times. All methods in a
comparison share the same decoder and the same source initialization, which
controls decoding variation without making the decoder cancel: decoding is
nonlinear in the field.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def composed_logits_batched(models, x_ctx: torch.Tensor, t: torch.Tensor,
                            lam: torch.Tensor) -> torch.Tensor:
    """``[B, L, V]`` composed logits with per-document weights.

    lam: ``[B, L, E]`` (rows on the simplex). Equivalent to
    :func:`src.compose.composed_logits` but without the shared-field
    restriction.
    """
    stack = torch.stack([m(x_ctx, t) for m in models], dim=2)  # [B, L, E, V]
    return (stack * lam[..., None]).sum(dim=2)


@torch.no_grad()
def one_step_decode(models, lam: torch.Tensor, y: torch.Tensor,
                    edit_mask: torch.Tensor, mask_id: int,
                    t_dec: float = 0.9, logC: torch.Tensor | None = None) -> torch.Tensor:
    """Fill editable positions from composed logits at a single time.

    y: ``[B, L]`` corrupted ids; edit_mask: ``[B, L]`` bool; lam ``[B, L, E]``.
    Visible tokens are returned unchanged.
    """
    B, L = y.shape
    x_ctx = torch.where(edit_mask, torch.full_like(y, mask_id), y)
    t = torch.full((B,), float(t_dec), device=y.device)
    logits = composed_logits_batched(models, x_ctx, t, lam)
    if logC is not None:
        logits = logits + logC
    pred = logits.argmax(dim=-1)
    return torch.where(edit_mask, pred, y)


@torch.no_grad()
def iterative_decode(models, lam: torch.Tensor, y: torch.Tensor,
                     edit_mask: torch.Tensor, mask_id: int,
                     steps: int = 12, t_hi: float = 0.95, t_lo: float = 0.05,
                     ) -> torch.Tensor:
    """Confidence-based iterative remasking decoder (mask channel).

    Maintains a partially committed sequence. At each of ``steps`` rounds
    with annealed time t (t_hi -> t_lo), compute composed logits with the
    still-uncommitted positions shown as [MASK]; commit the most confident
    fraction of uncommitted positions (cosine schedule); the final round
    commits everything. Visible (non-editable) tokens are clamped
    throughout. Deterministic (argmax commits).
    """
    B, L = y.shape
    device = y.device
    x = y.clone()
    remaining = edit_mask.clone()                       # positions still open
    n0 = remaining.sum(dim=1)                           # [B]

    for step in range(steps):
        frac_next = float(np.cos(np.pi / 2.0 * (step + 1) / steps))  # 1 -> 0
        t_now = t_hi + (t_lo - t_hi) * (step / max(steps - 1, 1))
        x_ctx = torch.where(remaining, torch.full_like(x, mask_id), x)
        t_vec = torch.full((B,), float(t_now), device=device)
        logits = composed_logits_batched(models, x_ctx, t_vec, lam)
        probs = F.softmax(logits, dim=-1)
        conf, pred = probs.max(dim=-1)                  # [B, L]

        if step == steps - 1:
            commit = remaining
        else:
            # Keep ceil(frac_next * n0) positions open; commit the rest,
            # choosing the highest-confidence open positions to commit.
            keep_open = torch.ceil(frac_next * n0.float()).long()      # [B]
            conf_open = torch.where(remaining, conf,
                                    torch.full_like(conf, -1.0))
            order = conf_open.argsort(dim=1, descending=True)          # [B, L]
            ranks = torch.empty_like(order)
            ranks.scatter_(1, order, torch.arange(L, device=device)
                           .expand(B, L))
            n_open = remaining.sum(dim=1)
            n_commit = (n_open - torch.minimum(keep_open, n_open)).clamp(min=0)
            commit = remaining & (ranks < n_commit[:, None])

        x = torch.where(commit, pred, x)
        remaining = remaining & ~commit
        if not remaining.any():
            break

    # Anything still open (numerical corner): fill greedily.
    if remaining.any():
        x_ctx = torch.where(remaining, torch.full_like(x, mask_id), x)
        t_vec = torch.full((B,), float(t_lo), device=device)
        logits = composed_logits_batched(models, x_ctx, t_vec, lam)
        x = torch.where(remaining, logits.argmax(dim=-1), x)
    return torch.where(edit_mask, x, y)
