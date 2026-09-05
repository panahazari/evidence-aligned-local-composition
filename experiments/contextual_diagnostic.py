"""Contextual 2x2 validation of the evidence gradient and its approximations.

The paper's theorem is exact for a normalized sequence EBM, while the deployed
estimator uses (a) a denoising-surrogate energy instead of the exact energy and
(b) a composed-logit sampler that is not known to target the EBM. This experiment
isolates those two approximations in a model small enough to enumerate, so every
exact quantity is available and each error term of the paper's decomposition can be
measured on its own.

Crucially the model is CONTEXTUAL, not position-factorized: each expert is a bigram
energy, so the per-position energy depends on the neighbouring token and the
surrogate energy genuinely differs from the exact one. A factorized categorical
model would make the two coincide and prove nothing.

Model.
  Tokens V, length L, m=2 experts. Expert i has per-position energy
      phi_i,0(x) = U_i[x_0],                       (unary at the first position)
      phi_i,l(x) = B_i[x_{l-1}, x_l]  for l>=1.    (bigram, contextual)
  Composed prior:  Q_lambda(x) ∝ exp( sum_l sum_i lambda_{l,i} phi_i,l(x) ),
  enumerated over all V^L sequences.
  Channel: substitution at rate r (informative everywhere, so the gradient does not
  vanish), p_c(y|x) = prod_l [ x_l==y_l ? 1-r : r/(V-1) ].
  Objective:  L(lambda; y) = log sum_x p_c(y|x) Q_lambda(x).

Exact gradient (Proposition, sequence level):
  dL/dlambda_{l,i} = E_{Q_lambda(.|y)}[phi_i,l(x)] - E_{Q_lambda}[phi_i,l(x)],
both computed by enumeration.

The 2x2:
  (1) exact energy   + exact expectations      -> g_star (the theorem)
  (2) surrogate energy + exact expectations     -> isolates energy-surrogate error
  (3) exact energy   + approximate (mean-field) expectations -> isolates sampler error
  (4) surrogate energy + approximate expectations -> the deployed combination

The approximate sampler is the composed-logit / mean-field law: positions drawn
independently from the composed local conditionals, which ignores the cross-position
coupling exactly as the real composed-logit sampler does. Its law != Q_lambda for a
contextual model, and we report TV(mean-field, Q_lambda).

Outputs: results.json (raw), and a printed summary. CPU only.

Usage:
    python contextual_2x2.py --V 4 --L 5 --seeds 20
"""
import argparse
import itertools
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------- the model

def all_sequences(V, L):
    return np.array(list(itertools.product(range(V), repeat=L)), dtype=int)  # [V^L, L]


def make_experts(V, rng):
    """Two contextual bigram experts with distinct, well-separated potentials."""
    U = rng.normal(0, 1.2, size=(2, V))                 # unary at position 0
    B = rng.normal(0, 1.2, size=(2, V, V))              # bigram potentials
    return U, B


def phi_all(seqs, U, B):
    """Per-position energy phi_i,l(x) for every sequence. Returns [m, V^L, L]."""
    S, L = seqs.shape
    m = U.shape[0]
    phi = np.zeros((m, S, L))
    for i in range(m):
        phi[i, :, 0] = U[i][seqs[:, 0]]
        for l in range(1, L):
            phi[i, :, l] = B[i][seqs[:, l - 1], seqs[:, l]]
    return phi


def log_Q(lam, phi):
    """Unnormalized log Q_lambda(x) for every sequence and the log-normalizer.
    lam: [L, m]; phi: [m, V^L, L]. Returns (logq [V^L], logZ)."""
    # sum_l sum_i lam[l,i] phi[i,:,l]
    contrib = np.einsum("li,ixl->x", lam, phi.transpose(0, 1, 2))  # [V^L]
    logZ = _logsumexp(contrib)
    return contrib - logZ, logZ


def _logsumexp(a, axis=None):
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


def channel_loglik(seqs, y, r, V):
    """log p_c(y|x) for substitution channel, every sequence. Returns [V^L]."""
    match = (seqs == y[None, :])
    per = np.where(match, np.log(1 - r), np.log(r / (V - 1)))
    return per.sum(axis=1)


# ------------------------------------------------------------- exact quantities

def objective(lam, phi, y, r, V, seqs):
    logq, _ = log_Q(lam, phi)
    ll = channel_loglik(seqs, y, r, V)
    return _logsumexp(logq + ll)


def exact_gradient(lam, phi, y, r, V, seqs):
    """g_star[l,i] = E_post[phi_i,l] - E_prior[phi_i,l], both exact."""
    logq, _ = log_Q(lam, phi)
    ll = channel_loglik(seqs, y, r, V)
    prior = np.exp(logq)                                  # normalized
    post_un = logq + ll
    post = np.exp(post_un - _logsumexp(post_un))
    m, _, L = phi.shape
    g = np.zeros((L, m))
    for i in range(m):
        for l in range(L):
            g[l, i] = (post * phi[i, :, l]).sum() - (prior * phi[i, :, l]).sum()
    return g


# --------------------------------------------------------- surrogate energy

def surrogate_energy(seqs, U, B, V, L):
    """Order-averaged conditional log score of each expert (the denoising surrogate).

    phi_hat_i,l(x) = E_S[ log q_i(x_l | x_S) ], S a uniform random subset of the
    other positions, q_i the expert-i vertex distribution Q_{e_i}. Computed exactly
    by enumerating subsets and marginalizing the enumerable vertex distribution.
    For a contextual expert this differs from the exact energy phi_i,l.
    Returns [m, V^L, L].
    """
    m = U.shape[0]
    S = seqs.shape[0]
    phi_hat = np.zeros((m, S, L))
    seq_index = {tuple(s): k for k, s in enumerate(seqs)}
    for i in range(m):
        # vertex distribution Q_{e_i}
        lam_i = np.zeros((L, m)); lam_i[:, i] = 1.0
        logq_i, _ = log_Q(lam_i, phi_all(seqs, U, B))
        q_i = np.exp(logq_i)                              # [V^L]
        others = [j for j in range(L)]
        for l in range(L):
            rest = [j for j in range(L) if j != l]
            # average over all subsets S of `rest` (uniform subset = uniform order predecessors)
            subs = []
            for k in range(len(rest) + 1):
                for combo in itertools.combinations(rest, k):
                    subs.append(set(combo))
            # weight each subset by 1/(number of subsets of its size)/(L) -> uniform over size then subset
            # uniform-order predecessor law: size k has prob 1/L, each size-k subset equally likely
            for x_idx, x in enumerate(seqs):
                acc = 0.0
                for Sset in subs:
                    k = len(Sset)
                    w = (1.0 / L) / _n_choose(len(rest), k)
                    # q_i(x_l | x_S): marginalize q_i over positions not in S and not l
                    acc += w * _cond_logprob(q_i, seqs, x, l, Sset, V)
                phi_hat[i, x_idx, l] = acc
    return phi_hat


def _n_choose(n, k):
    from math import comb
    return comb(n, k)


def _cond_logprob(q, seqs, x, l, Sset, V):
    """log q(x_l | x_S) by enumeration: sum over sequences matching x on S, vary x_l."""
    Slist = sorted(Sset)
    # mask of sequences agreeing with x on S
    agree = np.ones(len(seqs), dtype=bool)
    for j in Slist:
        agree &= (seqs[:, j] == x[j])
    # joint over x_l given S: sum q over agree & seq[:,l]==v
    num = 0.0
    denom = 0.0
    qa = q[agree]
    sl = seqs[agree][:, l]
    tot = qa.sum()
    if tot <= 0:
        return np.log(1.0 / V)
    pv = np.zeros(V)
    for v in range(V):
        pv[v] = qa[sl == v].sum()
    pv = pv / tot
    p = pv[x[l]]
    return float(np.log(p + 1e-12))


# --------------------------------------------------- approximate (mean-field) sampler

def meanfield_law(lam, U, B, seqs, V, L, clamp=None, y=None, r=None):
    """Composed-logit / mean-field law: positions independent, each from the composed
    local conditional given the current mean field. Returns a distribution over V^L
    (enumerable) so we can measure its discrepancy from Q_lambda exactly.

    This mirrors the real composed-logit sampler, which treats positions
    independently through per-position composed logits.
    """
    m = lam.shape[1]
    # composed local marginal at each position, using each expert's unary marginal
    # over that position under its own vertex (a mean-field surrogate of phi)
    # local logit_l(v) = sum_i lam[l,i] * s_i,l(v), where s_i,l(v) is expert i's
    # marginal log-prob of token v at position l under its vertex distribution.
    marg = np.zeros((m, L, V))
    for i in range(m):
        lam_i = np.zeros((L, m)); lam_i[:, i] = 1.0
        logq_i, _ = log_Q(lam_i, phi_all(seqs, U, B))
        q_i = np.exp(logq_i)
        for l in range(L):
            for v in range(V):
                marg[i, l, v] = q_i[seqs[:, l] == v].sum()
    marg = np.clip(marg, 1e-12, None)
    logit = np.einsum("li,ilv->lv", lam, np.log(marg))   # [L, V]
    if clamp is not None and y is not None:
        # posterior tilt: add channel log-likelihood per position, clamp visible
        for l in range(L):
            tilt = np.full(V, np.log(r / (V - 1)))
            tilt[y[l]] = np.log(1 - r)
            logit[l] = logit[l] + tilt
    P = np.exp(logit - _logsumexp(logit, axis=1)[:, None])   # [L, V] independent
    # law over full sequences = product of per-position marginals
    law = np.ones(len(seqs))
    for l in range(L):
        law *= P[seqs[:, l], l] if False else P[l][seqs[:, l]]
    law = law / law.sum()
    return law


def approx_gradient(lam, phi, y, r, V, seqs, U, B, L):
    """Gradient with expectations under the mean-field law instead of Q_lambda."""
    prior_law = meanfield_law(lam, U, B, seqs, V, L)
    post_law = meanfield_law(lam, U, B, seqs, V, L, clamp=True, y=y, r=r)
    m = phi.shape[0]
    g = np.zeros((L, m))
    for i in range(m):
        for l in range(L):
            g[l, i] = (post_law * phi[i, :, l]).sum() - (prior_law * phi[i, :, l]).sum()
    return g, prior_law, post_law


# ------------------------------------------------------------------- utilities

def tv(p, q):
    return 0.5 * np.abs(p - q).sum()


def finite_diff_grad(lam, phi, y, r, V, seqs, eps=1e-4):
    """Finite-difference gradient on the simplex tangent (per position)."""
    L, m = lam.shape
    g = np.zeros((L, m))
    for l in range(L):
        for i in range(m):
            for j in range(m):
                if j == i:
                    continue
                d = np.zeros((L, m)); d[l, i] = eps; d[l, j] = -eps
                fp = objective(_proj(lam + d), phi, y, r, V, seqs)
                fm = objective(_proj(lam - d), phi, y, r, V, seqs)
                g[l, i] += (fp - fm) / (2 * eps) / (m - 1)
    return g


def _proj(lam):
    lam = np.clip(lam, 1e-9, None)
    return lam / lam.sum(axis=1, keepdims=True)


def _center(g):
    # only the simplex-tangent (row-centered) part of a gradient is meaningful:
    # per position the objective is invariant to adding a constant to lambda_l's row.
    return g - g.mean(axis=1, keepdims=True)


def grad_stats(g, ref):
    a, b = _center(g).reshape(-1), _center(ref).reshape(-1)
    rmse = float(np.sqrt(np.mean((a - b) ** 2)))
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    # slope/intercept of g vs ref
    A = np.vstack([b, np.ones_like(b)]).T
    slope, intercept = np.linalg.lstsq(A, a, rcond=None)[0]
    return {"rmse": rmse, "cosine": cos, "slope": float(slope),
            "intercept": float(intercept)}


def recover(lam0, energy_grad_fn, steps=60, eta=0.5):
    """EG ascent using a supplied gradient function; returns recovered field."""
    lam = lam0.copy()
    for _ in range(steps):
        g = energy_grad_fn(lam)
        lam = lam * np.exp(eta * g)
        lam = lam / lam.sum(axis=1, keepdims=True)
    return lam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--V", type=int, default=4)
    ap.add_argument("--L", type=int, default=5)
    ap.add_argument("--rate", type=float, default=0.3)
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()

    seqs = all_sequences(a.V, a.L)
    agg = {k: [] for k in ["fd_check_cos", "g2_cos", "g2_rmse", "g3_cos", "g3_rmse",
                           "g4_cos", "g4_rmse", "tv_prior", "tv_post",
                           "field_err_exact", "field_err_surr_exact",
                           "field_err_exact_approx", "field_err_deployed"]}
    detail = []

    for seed in range(a.seeds):
        rng = np.random.default_rng(seed)
        U, B = make_experts(a.V, rng)
        phi = phi_all(seqs, U, B)
        phi_hat = surrogate_energy(seqs, U, B, a.V, a.L)

        # true field: route first half to expert 0, second half to expert 1
        lam_star = np.zeros((a.L, 2))
        lam_star[: a.L // 2, 0] = 1.0
        lam_star[a.L // 2:, 1] = 1.0
        lam_star = _proj(lam_star + 0.05)                 # soften off the vertices

        # sample a clean x from Q_lam_star, corrupt by substitution
        logq, _ = log_Q(lam_star, phi)
        x_star = seqs[rng.choice(len(seqs), p=np.exp(logq))]
        y = x_star.copy()
        flip = rng.random(a.L) < a.rate
        for l in np.where(flip)[0]:
            y[l] = rng.choice([v for v in range(a.V) if v != x_star[l]])

        lam0 = _proj(np.ones((a.L, 2)))

        # gradients at lam0
        g_star = exact_gradient(lam0, phi, y, a.rate, a.V, seqs)
        g_fd = finite_diff_grad(lam0, phi, y, a.rate, a.V, seqs)
        g2 = exact_gradient(lam0, phi_hat, y, a.rate, a.V, seqs)     # surrogate energy, exact expectations
        g3, prior_law, post_law = approx_gradient(lam0, phi, y, a.rate, a.V, seqs, U, B, a.L)
        g4, _, _ = approx_gradient(lam0, phi_hat, y, a.rate, a.V, seqs, U, B, a.L)

        # sampler discrepancy: TV(mean-field, exact) for prior and posterior
        exact_prior = np.exp(logq if False else log_Q(lam0, phi)[0])
        ll = channel_loglik(seqs, y, a.rate, a.V)
        exact_post = np.exp((log_Q(lam0, phi)[0] + ll) - _logsumexp(log_Q(lam0, phi)[0] + ll))

        agg["fd_check_cos"].append(grad_stats(g_star, g_fd)["cosine"])
        for tag, g in [("g2", g2), ("g3", g3), ("g4", g4)]:
            st = grad_stats(g, g_star)
            agg[f"{tag}_cos"].append(st["cosine"]); agg[f"{tag}_rmse"].append(st["rmse"])
        agg["tv_prior"].append(tv(prior_law, exact_prior))
        agg["tv_post"].append(tv(post_law, exact_post))

        # field recovery under each config
        fe = lambda lam: exact_gradient(lam, phi, y, a.rate, a.V, seqs)
        fs = lambda lam: exact_gradient(lam, phi_hat, y, a.rate, a.V, seqs)
        fa = lambda lam: approx_gradient(lam, phi, y, a.rate, a.V, seqs, U, B, a.L)[0]
        fd = lambda lam: approx_gradient(lam, phi_hat, y, a.rate, a.V, seqs, U, B, a.L)[0]
        agg["field_err_exact"].append(np.abs(recover(lam0, fe) - lam_star).mean())
        agg["field_err_surr_exact"].append(np.abs(recover(lam0, fs) - lam_star).mean())
        agg["field_err_exact_approx"].append(np.abs(recover(lam0, fa) - lam_star).mean())
        agg["field_err_deployed"].append(np.abs(recover(lam0, fd) - lam_star).mean())
        detail.append({"seed": seed})

    def ms(k):
        v = np.array(agg[k]); return {"mean": float(v.mean()), "std": float(v.std())}
    out = {"V": a.V, "L": a.L, "rate": a.rate, "seeds": a.seeds,
           "n_sequences": len(seqs), "summary": {k: ms(k) for k in agg}}
    json.dump(out, open(os.path.join(HERE, "results.json"), "w"), indent=1)

    S = out["summary"]
    print(f"contextual 2x2  (V={a.V}, L={a.L}, {len(seqs)} sequences, {a.seeds} seeds)\n")
    print(f"  finite-diff validates exact gradient: cosine {S['fd_check_cos']['mean']:.4f}")
    print("\n  gradient vs exact g* (cosine, RMSE):")
    print(f"    (2) surrogate energy + exact sampling : {S['g2_cos']['mean']:.3f}, {S['g2_rmse']['mean']:.3f}")
    print(f"    (3) exact energy + approx sampling    : {S['g3_cos']['mean']:.3f}, {S['g3_rmse']['mean']:.3f}")
    print(f"    (4) surrogate energy + approx sampling: {S['g4_cos']['mean']:.3f}, {S['g4_rmse']['mean']:.3f}")
    print(f"\n  sampler discrepancy  TV(mean-field, exact): prior {S['tv_prior']['mean']:.3f}, post {S['tv_post']['mean']:.3f}")
    print("\n  recovered-field MAE vs true field:")
    print(f"    (1) exact energy + exact sampling     : {S['field_err_exact']['mean']:.3f} +/- {S['field_err_exact']['std']:.3f}")
    print(f"    (2) surrogate energy + exact sampling : {S['field_err_surr_exact']['mean']:.3f} +/- {S['field_err_surr_exact']['std']:.3f}")
    print(f"    (3) exact energy + approx sampling    : {S['field_err_exact_approx']['mean']:.3f} +/- {S['field_err_exact_approx']['std']:.3f}")
    print(f"    (4) surrogate energy + approx sampling: {S['field_err_deployed']['mean']:.3f} +/- {S['field_err_deployed']['std']:.3f}")
    print("\n  wrote results.json")


if __name__ == "__main__":
    main()
