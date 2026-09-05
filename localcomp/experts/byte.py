"""
Tiny discrete flow-matching (DFM) denoiser for the synthetic categorical
experiment, plus the NELBO surrogate used to estimate -log q_i(x).

Why this exists
---------------
The exact experiment (run_exact_cat.py) recovers per-position composition
weights using the *exact* expert log-densities log q_i(v). A real
discrete-flow expert does not hand us a normalized log-density; it gives a
denoiser. The closest cheap quantity is the model's own denoising loss, which
is a (negative) ELBO surrogate for -log q_i(x). This file trains such experts
and exposes that surrogate so the recovery can be re-run with learned scores in
place of the exact densities.

Approximation, stated honestly
------------------------------
We use the conditional flow-matching / mixture-path denoising loss

    NELBO_i(x) ~ E_{t, x0} [ CE( model_i(x_t, t), x ) ],   x_t = x w.p. t, x0 w.p. 1-t,

and treat  log q_i(x) ~ -NELBO_i(x).  This is NOT the exact log-likelihood: it
is an upper bound on the negative ELBO up to constants, and the per-position
term is contextual (depends on the whole noised sequence) rather than the
factorized -log q_i(x_l) of the exact experts. We only ever use it through
*differences* and *relative* comparisons, where additive per-expert constants
cancel; see the recovery in run_tiny_dfm_cat.py.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(torch.linspace(0, math.log(10000), half, device=t.device) * -1.0)
        args = t[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.size(-1) < self.dim:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb


class TinyDFM(nn.Module):
    """Small non-causal Transformer denoiser: predicts logits for the clean
    token x1 at every position, given the intermediate x_t and time t."""

    def __init__(self, vocab_size: int, seq_len: int,
                 d_model: int = 64, n_layers: int = 2, n_heads: int = 4):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.time_emb = nn.Sequential(
            SinusoidalTimeEmbedding(d_model),
            nn.Linear(d_model, d_model), nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
        self.register_buffer("pos_ids", torch.arange(seq_len)[None, :])

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # x_t: [B, L] long, t: [B] float -> logits [B, L, V]
        h = self.tok_emb(x_t) + self.pos_emb(self.pos_ids[:, : x_t.size(1)])
        h = h + self.time_emb(t)[:, None, :]
        h = self.encoder(h)
        return self.head(self.norm(h))


# --------------------------------------------------------------------------
# Mixture path
# --------------------------------------------------------------------------

def build_xt(x1: torch.Tensor, t: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Sample x_t position-wise: x_t[l] = x1[l] with prob t, else a uniform
    source token x0[l]. x1: [B, L], t: [B]."""
    x0 = torch.randint(0, vocab_size, x1.shape, device=x1.device)
    keep = torch.rand(x1.shape, device=x1.device) < t[:, None]
    return torch.where(keep, x1, x0)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def train_dfm(model: TinyDFM,
              corpus: np.ndarray,
              val: np.ndarray,
              steps: int,
              batch_size: int,
              lr: float,
              device: str,
              eval_every: int = 100,
              rng: np.random.Generator | None = None) -> tuple[list, list]:
    """Train the denoiser on a fixed corpus. Returns (train_hist, val_hist),
    each a list of (step, mean_token_CE)."""
    rng = rng or np.random.default_rng(0)
    model.to(device).train()
    V = model.vocab_size
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    corpus_t = torch.as_tensor(corpus, dtype=torch.long, device=device)
    val_t = torch.as_tensor(val, dtype=torch.long, device=device)
    n = corpus_t.size(0)

    train_hist, val_hist = [], []
    for step in range(1, steps + 1):
        idx = torch.as_tensor(rng.integers(0, n, size=batch_size), device=device)
        x1 = corpus_t[idx]
        t = torch.rand(batch_size, device=device)
        x_t = build_xt(x1, t, V)
        logits = model(x_t, t)
        loss = F.cross_entropy(logits.reshape(-1, V), x1.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % eval_every == 0 or step == 1 or step == steps:
            train_hist.append((step, float(loss.detach())))
            val_hist.append((step, _val_loss(model, val_t, V)))
    model.eval()
    return train_hist, val_hist


@torch.no_grad()
def _val_loss(model: TinyDFM, val_t: torch.Tensor, V: int) -> float:
    was_training = model.training
    model.eval()
    t = torch.rand(val_t.size(0), device=val_t.device)
    x_t = build_xt(val_t, t, V)
    logits = model(x_t, t)
    loss = F.cross_entropy(logits.reshape(-1, V), val_t.reshape(-1))
    if was_training:
        model.train()
    return float(loss)


# --------------------------------------------------------------------------
# NELBO surrogate  (log q_i(x) ~ -NELBO_i(x))
# --------------------------------------------------------------------------

@torch.no_grad()
def per_position_nelbo(model: TinyDFM,
                       x: np.ndarray,
                       n_time_samples: int,
                       device: str) -> np.ndarray:
    """Estimate the per-position NELBO surrogate for clean sequences x [B, L].

    Returns nelbo [B, L] = average over a low-variance time grid of the
    denoising cross-entropy CE(model(x_t, t), x). A stratified time grid
    t_k = (k + 0.5) / K is used to reduce variance; one fresh source draw x0
    per time level."""
    model.eval()
    V = model.vocab_size
    x_t_clean = torch.as_tensor(x, dtype=torch.long, device=device)
    B, L = x_t_clean.shape
    accum = torch.zeros(B, L, device=device)
    times = (torch.arange(n_time_samples, device=device) + 0.5) / n_time_samples
    for tk in times:
        t = tk.expand(B)
        x_t = build_xt(x_t_clean, t, V)
        logits = model(x_t, t)
        logp = F.log_softmax(logits, dim=-1)
        ce = -logp.gather(-1, x_t_clean[..., None]).squeeze(-1)  # [B, L]
        accum += ce
    return (accum / n_time_samples).cpu().numpy()


def per_sequence_nelbo(model: TinyDFM, x: np.ndarray,
                       n_time_samples: int, device: str) -> np.ndarray:
    """Mean-per-token NELBO for each sequence, shape [B]."""
    return per_position_nelbo(model, x, n_time_samples, device).mean(axis=1)
