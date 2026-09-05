"""
Core library for the synthetic categorical decorruption experiment.

Everything here is exact and closed form. The objects are:

  * experts        : log-densities log q_i(v) over a vocabulary of size V
  * composition    : the per-position product-of-experts (geometric pool)
                       pi_lambda(v) = prod_i q_i(v)^{lambda_i} / Z(lambda)
  * corruption      : a known discrete channel c(y | x) given as a matrix
  * evidence        : the local marginal log-likelihood of an observation
                       L_l(lambda) = mean_n log sum_v c(y_nl | v) pi_lambda(v)

The experiment generates clean sequences from a *known* per-position weight
field lambda_star[l], corrupts them, and then recovers lambda_hat[l] by
maximizing the local evidence. The experts are shared across positions here
(only the weights vary with position), but every routine is written so a
per-position expert array [L, E, V] could be dropped in later (e.g. the
time-dependent denoising logits of a discrete flow expert).

No heavy dependencies: numpy for the exact path, torch only for the
simplex gradient optimizer so the code generalizes beyond two experts.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# Vocabulary and experts
# --------------------------------------------------------------------------

def make_vocab(vocab_size: int) -> list[str]:
    """Token names. For V divisible into thirds we use A/B/S groups, which
    makes the two experts and the shared tokens human readable; otherwise we
    fall back to generic names."""
    V = vocab_size
    g = V // 3
    if g > 0 and 3 * g == V:
        names = (
            [f"A{i}" for i in range(g)]
            + [f"B{i}" for i in range(g)]
            + [f"S{i}" for i in range(g)]
        )
        return names
    return [f"t{i}" for i in range(V)]


def group_ids(vocab_size: int) -> np.ndarray:
    """Return an array of group labels 0=A, 1=B, 2=S for each token.

    The first third of the vocabulary is the A group (favored by expert A),
    the second third the B group (favored by expert B), the last third the
    shared S group (favored, moderately, by both)."""
    V = vocab_size
    g = max(V // 3, 1)
    ids = np.full(V, 2, dtype=int)  # default to shared
    ids[0:g] = 0
    ids[g:2 * g] = 1
    ids[2 * g:] = 2
    return ids


def build_experts(vocab_size: int,
                  high: float = 2.5,
                  med: float = 0.0,
                  low: float = -2.5) -> np.ndarray:
    """Two categorical experts as *log densities*, shape [E=2, V].

    Expert A: high logit on A tokens, medium on shared S tokens, low on B.
    Expert B: high logit on B tokens, medium on shared S tokens, low on A.
    Every token keeps nonzero probability so the geometric pool is always
    well defined (full support, no zeros to fight in log space)."""
    ids = group_ids(vocab_size)
    logits_A = np.where(ids == 0, high, np.where(ids == 2, med, low)).astype(np.float64)
    logits_B = np.where(ids == 1, high, np.where(ids == 2, med, low)).astype(np.float64)
    log_q = np.stack([_log_softmax(logits_A), _log_softmax(logits_B)], axis=0)
    return log_q  # [2, V], rows are log q_i normalized over v


# --------------------------------------------------------------------------
# True per-position weight field
# --------------------------------------------------------------------------

def true_lambda(seq_len: int, pattern: str) -> np.ndarray:
    """Ground-truth weight field lambda_star, shape [L, 2] (weights for A, B).

    Patterns:
      segments    : first third pure A [1,0], second third pure B [0,1],
                    last third a genuine 50/50 fusion [0.5, 0.5].
      smooth      : lambda_A decreases linearly from 1 to 0 across positions.
      alternating : positions alternate between pure A and pure B.
    """
    L = seq_len
    lam = np.zeros((L, 2), dtype=np.float64)
    if pattern == "segments":
        a = L // 3
        b = 2 * L // 3
        lam[:a] = [1.0, 0.0]
        lam[a:b] = [0.0, 1.0]
        lam[b:] = [0.5, 0.5]
    elif pattern == "smooth":
        lam_A = np.linspace(1.0, 0.0, L)
        lam[:, 0] = lam_A
        lam[:, 1] = 1.0 - lam_A
    elif pattern == "alternating":
        lam[0::2] = [1.0, 0.0]
        lam[1::2] = [0.0, 1.0]
    else:
        raise ValueError(f"unknown pattern: {pattern}")
    return lam


# --------------------------------------------------------------------------
# Composition (geometric pool / product of experts)
# --------------------------------------------------------------------------

def composed_logits(lam: np.ndarray, log_q: np.ndarray) -> np.ndarray:
    """Unnormalized log pool. lam: [..., E], log_q: [E, V] -> [..., V].

    log prod_i q_i(v)^{lambda_i} = sum_i lambda_i log q_i(v) = (lam @ log_q)."""
    return lam @ log_q


def composed_pi(lam: np.ndarray, log_q: np.ndarray) -> np.ndarray:
    """Normalized composed categorical pi_lambda(v). Same shapes as above.

    The geometric-pool normalizer Z(lambda) = sum_v prod_i q_i(v)^{lambda_i}
    is just a softmax over the V tokens, exact and cheap in discrete space."""
    return _softmax(composed_logits(lam, log_q))


# --------------------------------------------------------------------------
# Data generation
# --------------------------------------------------------------------------

def generate_clean(log_q: np.ndarray,
                   lam_star: np.ndarray,
                   num_samples: int,
                   rng: np.random.Generator) -> np.ndarray:
    """Sample clean sequences x of shape [N, L] from the per-position pool."""
    L = lam_star.shape[0]
    V = log_q.shape[1]
    pi = composed_pi(lam_star, log_q)           # [L, V]
    cdf = np.cumsum(pi, axis=1)                  # [L, V]
    u = rng.random((num_samples, L))             # [N, L]
    # searchsorted per position
    x = np.empty((num_samples, L), dtype=int)
    for l in range(L):
        x[:, l] = np.searchsorted(cdf[l], u[:, l], side="right")
    np.clip(x, 0, V - 1, out=x)
    return x


# --------------------------------------------------------------------------
# Corruption channels
# --------------------------------------------------------------------------

MASK = "MASK"


def channel_matrix(corruption_type: str, vocab_size: int, rate: float) -> np.ndarray:
    """Return the channel likelihood matrix C, where C[y, v] = p(observe y | clean v).

    replace : observed value y lives in {0..V-1}.  C is [V, V].
              p(y | v) = (1 - r) [y == v] + r / V
              (with prob r the token is replaced by a uniform draw over V).
    mask    : observed value y lives in {0..V-1} plus a MASK index = V.  C is [V+1, V].
              for kept tokens y < V :  p(y | v) = (1 - r) [y == v]
              for MASK (y = V)      :  p(MASK | v) = r          (uniform in v -> no info)
    """
    V = vocab_size
    r = rate
    if corruption_type == "replace":
        C = np.full((V, V), r / V, dtype=np.float64)
        C += (1.0 - r) * np.eye(V)
        return C
    if corruption_type == "mask":
        C = np.zeros((V + 1, V), dtype=np.float64)
        C[:V, :] = (1.0 - r) * np.eye(V)
        C[V, :] = r
        return C
    raise ValueError(f"unknown corruption_type: {corruption_type}")


def corrupt(x: np.ndarray,
            corruption_type: str,
            vocab_size: int,
            rate: float,
            rng: np.random.Generator) -> np.ndarray:
    """Apply the channel to clean sequences x [N, L] -> observed y [N, L].

    For 'mask' the observed MASK token is encoded as the integer V (one past
    the clean vocabulary), matching channel_matrix above."""
    V = vocab_size
    y = x.copy()
    hit = rng.random(x.shape) < rate
    if corruption_type == "replace":
        rand_tok = rng.integers(0, V, size=x.shape)
        y[hit] = rand_tok[hit]
    elif corruption_type == "mask":
        y[hit] = V  # MASK index
    else:
        raise ValueError(f"unknown corruption_type: {corruption_type}")
    return y


def observed_counts(y: np.ndarray, num_obs: int) -> np.ndarray:
    """Per-position histogram of observed values, shape [L, num_obs]."""
    L = y.shape[1]
    counts = np.zeros((L, num_obs), dtype=np.float64)
    for l in range(L):
        counts[l] = np.bincount(y[:, l], minlength=num_obs)
    return counts


# --------------------------------------------------------------------------
# Evidence and weight recovery
# --------------------------------------------------------------------------

_EPS = 1e-12


def evidence_grid_two_experts(log_q: np.ndarray,
                              counts: np.ndarray,
                              C: np.ndarray,
                              num_grid: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact grid search for two experts.

    Sweep a in linspace(0, 1, num_grid) with lambda = [a, 1 - a]. For every
    grid point and position compute the mean local log-evidence
        L_l(a) = (1/N) sum_n log sum_v C[y_nl, v] pi_a(v).

    Returns (a_grid [G], evidence [G, L])."""
    N = counts.sum(axis=1).max()  # samples per position (same for all l)
    a_grid = np.linspace(0.0, 1.0, num_grid)
    lam_grid = np.stack([a_grid, 1.0 - a_grid], axis=1)   # [G, 2]
    pi = composed_pi(lam_grid, log_q)                     # [G, V]
    M = pi @ C.T                                          # [G, num_obs] = sum_v pi(v) C[y,v]
    logM = np.log(M + _EPS)                               # [G, num_obs]
    evidence = (logM @ counts.T) / N                      # [G, L]
    return a_grid, evidence


def recover_grid(log_q: np.ndarray,
                 counts: np.ndarray,
                 C: np.ndarray,
                 num_grid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Grid-search recovery. Returns (lam_hat [L, 2], a_grid, evidence [G, L])."""
    a_grid, evidence = evidence_grid_two_experts(log_q, counts, C, num_grid)
    best = np.argmax(evidence, axis=0)                    # [L]
    a_hat = a_grid[best]
    lam_hat = np.stack([a_hat, 1.0 - a_hat], axis=1)
    return lam_hat, a_grid, evidence


def recover_gradient(log_q: np.ndarray,
                     counts: np.ndarray,
                     C: np.ndarray,
                     steps: int = 400,
                     lr: float = 0.05) -> np.ndarray:
    """Simplex gradient recovery via lambda_l = softmax(theta_l), Adam ascent
    on the total evidence. Generalizes to E > 2 experts. Returns lam_hat [L, E].

    torch is used only here; the objective is identical to the grid search."""
    import torch

    E, V = log_q.shape
    L = counts.shape[0]
    N = counts.sum(axis=1).max()

    log_q_t = torch.tensor(log_q, dtype=torch.float64)
    C_t = torch.tensor(C, dtype=torch.float64)
    counts_t = torch.tensor(counts, dtype=torch.float64)

    theta = torch.zeros(L, E, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=lr)

    for _ in range(steps):
        opt.zero_grad()
        lam = torch.softmax(theta, dim=1)                 # [L, E]
        logits = lam @ log_q_t                            # [L, V]
        log_pi = torch.log_softmax(logits, dim=1)         # [L, V]
        pi = torch.exp(log_pi)                            # [L, V]
        M = pi @ C_t.T                                    # [L, num_obs]
        logM = torch.log(M + _EPS)
        evidence = (counts_t * logM).sum() / N            # scalar (sum over positions)
        (-evidence).backward()
        opt.step()

    with torch.no_grad():
        lam = torch.softmax(theta, dim=1).numpy()
    return lam


# --------------------------------------------------------------------------
# Reconstruction (posterior MAP under a given weight field)
# --------------------------------------------------------------------------

def reconstruct_map(log_q: np.ndarray,
                    lam: np.ndarray,
                    C: np.ndarray,
                    y: np.ndarray) -> np.ndarray:
    """MAP reconstruction xhat [N, L] under posterior_l(v) ~ C[y, v] pi_lam_l(v).

    lam is a per-position field [L, 2]. The posterior multiplies the channel
    likelihood column for the observed y by the composed prior, per position."""
    L = y.shape[0] if y.ndim == 1 else y.shape[1]
    pi = composed_pi(lam, log_q)                          # [L, V]
    xhat = np.empty_like(y)
    for l in range(pi.shape[0]):
        like = C[y[:, l], :]                              # [N, V]  channel likelihood
        post = like * pi[l][None, :]                      # [N, V]  unnormalized posterior
        xhat[:, l] = np.argmax(post, axis=1)
    return xhat


def token_accuracy(xhat: np.ndarray, x_true: np.ndarray) -> float:
    return float(np.mean(xhat == x_true))


# --------------------------------------------------------------------------
# Small numerical helpers
# --------------------------------------------------------------------------

def _log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(logits, axis=axis, keepdims=True)
    z = logits - m
    return z - np.log(np.sum(np.exp(z), axis=axis, keepdims=True))


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.exp(_log_softmax(logits, axis=axis))
