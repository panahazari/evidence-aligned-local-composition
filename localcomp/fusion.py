"""Adapted test-time fusion baselines from the literature.

Three published method families, adapted to the corrupted-window setting and
computed from ONE shared quantity: each expert's per-position denoising score
of the window's VISIBLE tokens. Masked positions carry no target and are
excluded from every score. All fields produced here feed the same composed
decoder as every other method, so only the weight rule differs.

  packllm_sim         PackLLM-sim (Mavromatis et al., 2024): one global weight
                      per window, softmax over experts of the negative mean
                      visible-token NELBO at a fixed temperature.
  packllm_opt         PackLLM-opt: greedy fusion. Experts are ordered by
                      individual visible NELBO; each next expert is mixed in
                      by a line search that minimizes the composed model's
                      visible-token cross-entropy. The candidate mixtures are
                      evaluated under the SAME weighted-logit composition the
                      decoder uses, so the optimized objective matches the
                      deployed operator.
  demix_router        DEMix-style posterior routing (Gururangan et al., 2022):
                      per-position Bayesian responsibilities
                      softmax(-beta * NELBO) over experts. Masked positions
                      inherit a windowed average of the nearest visible
                      positions' scores (DEMix conditions on visible history;
                      a masked token has none of its own).
  best_single_marginal  Marginal-evidence single-expert selection in the
                      spirit of evidence-based model selection (Wang & Bouman,
                      2026). Under the mask channel the corrupted window's
                      evidence factorizes into a weight-independent channel
                      term and the marginal likelihood of the visible tokens,
                      so selecting the expert with the lowest visible-token
                      NELBO is a marginal-evidence selector. This differs from
                      the own-posterior NELBO heuristic used by
                      ``best_single_evidence``, which scores each expert on
                      its own reconstructions.

Honesty note: the NELBO is the same surrogate for ``-log q_i`` used
everywhere else in this experiment (see ``src.scoring``); for the replacement
channel the visible-token factorization is not exact and these baselines are
heuristics there too.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .scoring import _stratified_times
from .smoothing import smooth_lambda


@torch.no_grad()
def visible_context_cache(
    models,
    scheduler,
    mask_id: int,
    y: torch.Tensor,
    edit_mask: torch.Tensor,
    n_time_samples: int,
    seed: int = 0,
):
    """Score every expert on the visible tokens of one corrupted window.

    y: ``[L]`` corrupted ids; edit_mask: ``[L]`` bool (True = corrupted).

    Returns ``(scores, cache, vis)`` where

      * scores: ``[L, E]`` float64, per-position NELBO of the visible token
        under each expert, ``nan`` at masked rows;
      * cache: list over time samples of ``(x_t, logits)`` with logits
        ``[E, L, V]``, for re-scoring candidate mixtures on the same noise;
      * vis: ``[L]`` bool numpy, visible positions.

    The noising path matches ``src.scoring.per_position_nelbo``: stratified
    times, mask-source two-point path, the model's own scheduler. Masked
    positions are shown as ``mask_id`` in the context at every time.
    """
    device = y.device
    L = y.shape[0]
    E = len(models)
    x = torch.where(edit_mask, torch.full_like(y, mask_id), y)[None]  # [1, L]
    gen = torch.Generator(device="cpu").manual_seed(seed)

    accum = torch.zeros(L, E, device=device)
    cache = []
    times = _stratified_times(n_time_samples, device).clamp(1e-4, 1.0 - 1e-4)
    for tk in times:
        t = tk.expand(1)
        kappa, _ = scheduler(t)
        keep = (torch.rand(x.shape, generator=gen) < kappa.cpu()[:, None]).to(device)
        x_t = torch.where(keep, x, torch.full_like(x, mask_id))
        logits = torch.stack([m(x_t, t)[0] for m in models])        # [E, L, V]
        cache.append((x_t, logits))
        logp = F.log_softmax(logits.float(), dim=-1)
        ce = -logp.gather(-1, y[None, :, None].expand(E, L, 1)).squeeze(-1)
        accum += ce.T                                               # [L, E]

    scores = (accum / n_time_samples).cpu().numpy().astype(np.float64)
    vis = (~edit_mask).cpu().numpy()
    scores[~vis] = np.nan
    return scores, cache, vis


def _composed_visible_ce(cache, y: torch.Tensor, vis: np.ndarray,
                         lam_g: np.ndarray) -> float:
    """Visible-token CE of the lam_g-weighted composed logits, on the cached
    noisings (identical across candidate mixtures)."""
    device = y.device
    w = torch.tensor(lam_g, dtype=torch.float32, device=device)     # [E]
    vis_t = torch.tensor(vis, device=device)
    tot, n = 0.0, 0
    for _, logits in cache:
        comp = (logits.float() * w[:, None, None]).sum(0)           # [L, V]
        logp = F.log_softmax(comp, dim=-1)
        ce = -logp.gather(-1, y[:, None]).squeeze(-1)               # [L]
        tot += float(ce[vis_t].sum())
        n += int(vis_t.sum())
    return tot / max(n, 1)


def packllm_sim_field(scores: np.ndarray, vis: np.ndarray,
                      temperature: float = 0.1) -> np.ndarray:
    """Constant field: softmax over experts of -mean visible NELBO / T."""
    L, E = scores.shape
    m = np.nanmean(scores[vis], axis=0)                             # [E]
    z = -(m - m.min()) / max(temperature, 1e-6)
    lam = np.exp(z) / np.exp(z).sum()
    return np.tile(lam, (L, 1))


def packllm_opt_field(cache, y: torch.Tensor, scores: np.ndarray,
                      vis: np.ndarray,
                      grid: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Greedy PackLLM-opt: start from the best individual expert, then mix in
    each remaining expert (ordered by individual fit) with a line search on
    the composed visible-token CE. Returns (field, record)."""
    L, E = scores.shape
    if grid is None:
        grid = np.linspace(0.05, 0.95, 19)
    indiv = np.nanmean(scores[vis], axis=0)                         # [E]
    order = list(np.argsort(indiv))
    lam = np.zeros(E)
    lam[order[0]] = 1.0
    best_ce = _composed_visible_ce(cache, y, vis, lam)
    for j in order[1:]:
        e_j = np.zeros(E)
        e_j[j] = 1.0
        cand_best, cand_ce = None, best_ce
        for a in grid:
            cand = (1.0 - a) * lam + a * e_j
            ce = _composed_visible_ce(cache, y, vis, cand)
            if ce < cand_ce:
                cand_best, cand_ce = cand, ce
        if cand_best is not None:
            lam, best_ce = cand_best, cand_ce
    rec = {"lambda": lam.tolist(), "visible_ce": best_ce,
           "individual_nelbo": indiv.tolist()}
    return np.tile(lam, (L, 1)), rec


def demix_field(scores: np.ndarray, vis: np.ndarray, beta: float = 1.0,
                fill_window: int = 8,
                smoothing: dict | None = None) -> np.ndarray:
    """DEMix-style per-position posterior over experts.

    Masked rows take the mean score of visible positions within an expanding
    window (starting at ``fill_window``); the field is then
    softmax(-beta * score) per row, followed by the run's standard smoothing
    so its treatment matches the other local fields.
    """
    L, E = scores.shape
    filled = scores.copy()
    vis_idx = np.where(vis)[0]
    if vis_idx.size == 0:
        return np.full((L, E), 1.0 / E)
    for l in np.where(~vis)[0]:
        w = fill_window
        while True:
            near = vis_idx[np.abs(vis_idx - l) <= w]
            if near.size:
                filled[l] = scores[near].mean(axis=0)
                break
            w *= 2
    z = -beta * (filled - filled.min(axis=1, keepdims=True))
    lam = np.exp(z)
    lam /= lam.sum(axis=1, keepdims=True)
    if smoothing is not None:
        lam = smooth_lambda(lam, **smoothing)
    return lam


def best_single_marginal_field(scores: np.ndarray, vis: np.ndarray
                               ) -> tuple[np.ndarray, dict]:
    """One-hot field for the expert with the lowest mean visible NELBO."""
    L, E = scores.shape
    m = np.nanmean(scores[vis], axis=0)
    i = int(np.argmin(m))
    lam = np.zeros((L, E))
    lam[:, i] = 1.0
    return lam, {"picked_index": i, "visible_nelbo": m.tolist()}
