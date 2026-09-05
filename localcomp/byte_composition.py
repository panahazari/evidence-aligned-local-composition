"""Local product composition of DFM experts + evidence-maximized weight recovery.

Composition (per position ``l``, vocab entry ``v``):

    f_lambda(x_t,t)[l,v] = sum_i lambda_{l,i} * f_i(x_t,t)[l,v]

Posterior / decorruption logits add channel guidance:

    f_post(x_t,t)[l,v] = f_lambda(x_t,t)[l,v] + rho * log p_c(y_l | x_l = v)

Sampling uses a composed-logit denoising approximation (re-noising with the
mask source between steps). This is an *approximate* sampler, NOT an exact
discrete-flow reverse process, and the local categorical product normalizer is
not the exact full-DFM normalizer. We use it only to draw prior/posterior
samples for the evidence gradient and to reconstruct documents.

Weight recovery uses the NELBO-gap evidence gradient with multiplicative
weights, then optional 1-D total-variation smoothing for single-document
spatial coherence (see :mod:`src.tv`).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .scoring import score_experts_per_position
from .smoothing import smooth_lambda


# --------------------------------------------------------------------------
# Channel log-likelihood  log p_c(y_l | x_l = v)
# --------------------------------------------------------------------------

def channel_loglik(
    y: torch.Tensor,
    kind: str,
    vocab_size: int,
    mask_id: int,
    rate: float = 0.0,
    neg_inf: float = -1e9,
) -> torch.Tensor:
    """Return ``[B, L, V]`` log channel likelihood for observed tokens ``y``.

    mask:    masked positions (y == mask_id) are uninformative (uniform over v,
             returned as a constant 0); known positions put all mass on v == y.
    replace: p_c(y|v) = (1 - r) * 1[y == v] + r / V  at every position.
    """
    B, L = y.shape
    device = y.device
    if kind == "mask":
        logC = torch.zeros(B, L, vocab_size, device=device)
        known = y != mask_id  # [B, L]
        if known.any():
            # All mass on v == y for known positions.
            logC[known] = neg_inf
            idx = y.clamp(0, vocab_size - 1)
            logC.scatter_(-1, idx.unsqueeze(-1), 0.0)
            # Re-zero the masked rows (scatter touched them too).
            logC[~known] = 0.0
        return logC
    if kind == "replace":
        r = float(rate)
        base = r / float(vocab_size)
        probs = torch.full((B, L, vocab_size), base, device=device)
        idx = y.clamp(0, vocab_size - 1)
        probs.scatter_add_(
            -1, idx.unsqueeze(-1), torch.full_like(idx, (1.0 - r), dtype=probs.dtype).unsqueeze(-1)
        )
        return torch.log(probs.clamp_min(1e-20))
    raise ValueError(f"unknown channel kind: {kind}")


# --------------------------------------------------------------------------
# Composed denoising sampler
# --------------------------------------------------------------------------

def _as_lambda_tensor(lam, L: int, E: int, device) -> torch.Tensor:
    lam_t = torch.as_tensor(lam, dtype=torch.float32, device=device)
    if lam_t.ndim == 1:  # [E] -> broadcast over positions
        lam_t = lam_t[None, :].expand(L, E).contiguous()
    return lam_t  # [L, E]


@torch.no_grad()
def composed_logits(models, x_ctx, t, lam_t) -> torch.Tensor:
    """f_lambda(x_t,t): ``[B, L, V]`` from per-position weights ``lam_t`` ``[L, E]``."""
    stack = torch.stack([m(x_ctx, t) for m in models], dim=2)  # [B, L, E, V]
    return (stack * lam_t[None, :, :, None]).sum(dim=2)        # [B, L, V]


@torch.no_grad()
def sample_composed(
    models,
    lam,
    batch_size: int,
    block_size: int,
    mask_id: int,
    vocab_size: int,
    steps: int = 8,
    temperature: float = 1.0,
    device: str = "cpu",
    y: torch.Tensor | None = None,
    edit_mask: torch.Tensor | None = None,
    channel: dict | None = None,
    rho: float = 1.0,
    final_mode: str = "sample",
) -> torch.Tensor:
    """Approximate composed-logit denoising sampler.

    Prior:     ``y is None`` -> start from all-mask, every position editable.
    Posterior: ``y`` given -> known positions (``edit_mask == False``) clamped
               to ``y``; channel guidance ``rho * log p_c`` added to the logits.

    Returns clean token ids ``[batch_size, L]``.
    """
    E = len(models)
    L = block_size
    lam_t = _as_lambda_tensor(lam, L, E, device)

    if y is not None:
        y = y.to(device)
        if y.ndim == 1:
            y = y[None, :]
        if y.size(0) == 1 and batch_size > 1:
            y = y.expand(batch_size, L).contiguous()
        batch_size = y.size(0)
        if edit_mask is None:
            edit_mask = torch.ones_like(y, dtype=torch.bool)
        else:
            edit_mask = edit_mask.to(device)
            if edit_mask.ndim == 1:
                edit_mask = edit_mask[None, :].expand(batch_size, L).contiguous()
        x_ctx = torch.where(edit_mask, torch.full_like(y, mask_id), y)
        logC = None
        if channel is not None:
            logC = rho * channel_loglik(
                y, channel["kind"], vocab_size, mask_id, channel.get("rate", 0.0)
            )
    else:
        x_ctx = torch.full((batch_size, L), mask_id, dtype=torch.long, device=device)
        edit_mask = torch.ones_like(x_ctx, dtype=torch.bool)
        logC = None

    for step in range(steps):
        t_now = (step + 0.5) / max(steps, 1)
        t_vec = torch.full((batch_size,), float(t_now), device=device)
        logits = composed_logits(models, x_ctx, t_vec, lam_t)
        if logC is not None:
            logits = logits + logC
        logits = logits / max(temperature, 1e-6)

        last = step == steps - 1
        if last and final_mode == "map":
            x_clean = logits.argmax(dim=-1)
        else:
            probs = F.softmax(logits, dim=-1).reshape(-1, vocab_size)
            x_clean = torch.multinomial(probs, 1).reshape(batch_size, L)

        # Keep known (non-editable) positions fixed at the observation.
        if y is not None:
            x_clean = torch.where(edit_mask, x_clean, y)

        if last:
            return x_clean

        # Re-noise to the next time level with the mask source.
        next_t = (step + 1.0) / max(steps, 1)
        x0 = torch.full_like(x_clean, mask_id)
        keep = torch.rand_like(x_clean.float()) < next_t
        x_ctx = torch.where(keep, x_clean, x0)
        if y is not None:
            x_ctx = torch.where(edit_mask, x_ctx, y)

    raise RuntimeError("sampler loop did not return")


# --------------------------------------------------------------------------
# Evidence-gradient weight recovery (multiplicative weights)
# --------------------------------------------------------------------------

def _softmax_rows(theta: np.ndarray) -> np.ndarray:
    z = theta - theta.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def recover_lambda_document(
    models,
    scheduler,
    mask_id: int,
    vocab_size: int,
    y: torch.Tensor,
    edit_mask: torch.Tensor,
    channel: dict,
    *,
    block_size: int,
    device: str,
    iters: int = 40,
    eta: float = 1.0,
    sample_batch: int = 64,
    sampler_steps: int = 8,
    n_time_samples: int = 4,
    rho: float = 1.0,
    smoothing: dict | None = None,
    trace_every: int = 5,
    init_lambda: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """Recover per-position weights ``lambda_l`` for ONE corrupted document.

    Evidence gradient (NELBO gap), per position ``l`` and expert ``i``:

        g_{l,i} ~ - E_post[NELBO_{i,l}] + E_prior[NELBO_{i,l}]

    Multiplicative-weights update ``lambda_{l,i} <- lambda_{l,i} exp(eta g_{l,i})``
    (row-normalized), with optional spatial smoothing each step.
    """
    E = len(models)
    L = block_size
    lam = np.full((L, E), 1.0 / E) if init_lambda is None else init_lambda.copy()
    hist: list[dict] = []

    for it in range(1, iters + 1):
        x_prior = sample_composed(
            models, lam, sample_batch, L, mask_id, vocab_size,
            steps=sampler_steps, device=device, final_mode="sample",
        )
        x_post = sample_composed(
            models, lam, sample_batch, L, mask_id, vocab_size,
            steps=sampler_steps, device=device, y=y, edit_mask=edit_mask,
            channel=channel, rho=rho, final_mode="sample",
        )
        prior_nelbo = score_experts_per_position(
            models, x_prior, scheduler, mask_id, n_time_samples
        ).cpu().numpy()  # [L, E]
        post_nelbo = score_experts_per_position(
            models, x_post, scheduler, mask_id, n_time_samples
        ).cpu().numpy()
        g = prior_nelbo - post_nelbo  # [L, E]

        lam = _softmax_rows(np.log(lam + 1e-12) + eta * g)
        if smoothing is not None:
            lam = smooth_lambda(lam, **smoothing)

        if it == 1 or it % trace_every == 0 or it == iters:
            hist.append(
                {
                    "iter": it,
                    "mean_abs_gap": float(np.mean(np.abs(g))),
                    "lambda_prose_mean": float(lam[:, 0].mean()),
                    "lambda_prose_std": float(lam[:, 0].std()),
                }
            )
    return lam, hist


def recover_global_independent(
    models,
    scheduler,
    mask_id: int,
    vocab_size: int,
    y: torch.Tensor,
    edit_mask: torch.Tensor,
    channel: dict,
    *,
    block_size: int,
    device: str,
    iters: int = 30,
    eta: float = 1.0,
    sample_batch: int = 48,
    sampler_steps: int = 8,
    n_time_samples: int = 4,
    rho: float = 1.0,
) -> np.ndarray:
    """A genuinely independent global weight: lambda_l = lambda for every position.

    This is NOT ``global_lambda_from_local``. That function averages the recovered
    local field, so the resulting "baseline" is a function of our own method's
    output and shares all of its information. Here the global weight is optimized
    on its own terms: it starts uniform, and at every iteration it draws its own
    prior and posterior particles *under its own current global weight*, forms its
    own evidence gradient, pools that gradient over positions, and takes its own
    multiplicative step. No local field is ever computed.

    Returns the broadcast field [L, E], so it can be decoded by the same decoder.
    """
    E = len(models)
    L = block_size
    g_vec = np.full(E, 1.0 / E)

    for _ in range(iters):
        lam = np.repeat(g_vec[None, :], L, axis=0)          # its own current field
        x_prior = sample_composed(
            models, lam, sample_batch, L, mask_id, vocab_size,
            steps=sampler_steps, device=device, final_mode="sample",
        )
        x_post = sample_composed(
            models, lam, sample_batch, L, mask_id, vocab_size,
            steps=sampler_steps, device=device, y=y, edit_mask=edit_mask,
            channel=channel, rho=rho, final_mode="sample",
        )
        prior_nelbo = score_experts_per_position(
            models, x_prior, scheduler, mask_id, n_time_samples
        ).cpu().numpy()
        post_nelbo = score_experts_per_position(
            models, x_post, scheduler, mask_id, n_time_samples
        ).cpu().numpy()
        g = (prior_nelbo - post_nelbo).mean(axis=0)          # pooled over positions
        g_vec = np.exp(np.log(g_vec + 1e-12) + eta * g)
        g_vec = g_vec / g_vec.sum()

    return np.repeat(g_vec[None, :], L, axis=0)


def global_lambda_from_local(lam_local: np.ndarray) -> np.ndarray:
    """Collapse a local field to a single global weight (mean over positions),
    broadcast back to ``[L, E]``. A simple 'global learned weight' baseline."""
    mean = lam_local.mean(axis=0, keepdims=True)
    mean = mean / mean.sum(axis=1, keepdims=True)
    return np.repeat(mean, lam_local.shape[0], axis=0)


def constant_field(L: int, weights) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    return np.repeat(w[None, :], L, axis=0)
