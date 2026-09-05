#!/usr/bin/env python
"""
Stage 3: full learned tiny-DFM composition for synthetic categorical decorruption.

Stage 2 kept sampling exact and swapped only the score:

    log q_i(x_l)  ~  -NELBO_i,l(x).

This script takes the next step. It still uses the same tiny DFM experts and
the same NELBO-gap evidence gradient, but the prior and posterior samples used
inside that gradient are drawn from an approximate learned sampler:

    prior logits      = sum_i lambda_l,i * model_i(x_t, t)[l, :]
    posterior logits  = prior logits + log C[y_l | x_l = v].

The sampler is a composed-logit denoising approximation, not an exact discrete
flow likelihood or exact reverse process. It is useful here because the toy
also lets us keep exact/oracle/scoring-only baselines next to the learned path,
so the cost of replacing exact sampling is visible.

Run:
    python experiments/categorical_simulator.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))  # repo root

from localcomp import categorical as cl
from localcomp.experts import byte as dfm


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=["cpu", "cuda"],
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num-train", type=int, default=12000)
    p.add_argument("--num-val", type=int, default=1200)
    p.add_argument("--num-samples", type=int, default=3000)
    p.add_argument("--seq-len", type=int, default=48)
    p.add_argument("--vocab-size", type=int, default=12)
    p.add_argument("--pattern", choices=["segments", "smooth", "alternating"],
                   default="segments")
    p.add_argument("--corruption-type", choices=["replace", "mask"], default="replace")
    p.add_argument("--corruption-rate", type=float, default=0.4)
    p.add_argument("--separation", type=float, default=2.5,
                   help="expert logit separation (controls KL(qA||qB))")

    p.add_argument("--train-steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--reuse-models", dest="reuse_models", action="store_true",
                   default=True, help="reuse matching checkpoints from out-dir")
    p.add_argument("--no-reuse-models", dest="reuse_models", action="store_false")

    p.add_argument("--n-time-samples", type=int, default=6,
                   help="time grid size for NELBO scoring")
    p.add_argument("--num-grid", type=int, default=101)
    p.add_argument("--calibration", choices=["none", "zscore"], default="none",
                   help="zscore divides each expert's NELBO-gap by its own-val std")
    p.add_argument("--scoring-iters", type=int, default=100,
                   help="Stage-2-style scoring-only recovery iterations")
    p.add_argument("--full-iters", type=int, default=80,
                   help="full learned-sampling recovery iterations")
    p.add_argument("--recover-lr", type=float, default=1.0)
    p.add_argument("--recover-batch", type=int, default=384)
    p.add_argument("--trace-every", type=int, default=10)

    p.add_argument("--sampler-steps", type=int, default=6,
                   help="learned denoising steps for prior/posterior samples")
    p.add_argument("--sampler-temperature", type=float, default=1.0)
    p.add_argument("--posterior-likelihood-scale", type=float, default=1.0)
    p.add_argument("--sampler-batch-size", type=int, default=1024)
    p.add_argument("--sampler-eval-samples", type=int, default=1000)
    p.add_argument("--recon-learned-samples", type=int, default=2000,
                   help="number of observations for learned posterior reconstruction")

    p.add_argument("--out-dir", type=str,
                   default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "out_full_dfm"))
    return p.parse_args()


# --------------------------------------------------------------------------
# Exact posterior sampling baseline
# --------------------------------------------------------------------------

def sample_posterior_exact(log_q: np.ndarray, lam: np.ndarray, C: np.ndarray,
                           y_obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Exact toy posterior draw p(x_l | y_l, lambda). Used only for the
    scoring-only baseline inherited from Stage 2."""
    pi = cl.composed_pi(lam, log_q)                  # [L, V]
    M, L = y_obs.shape
    x = np.empty((M, L), dtype=int)
    for l in range(L):
        post = C[y_obs[:, l], :] * pi[l][None, :]
        post = post / post.sum(axis=1, keepdims=True)
        cdf = np.cumsum(post, axis=1)
        u = rng.random((M, 1))
        x[:, l] = (u < cdf).argmax(axis=1)
    return x


# --------------------------------------------------------------------------
# Learned composed-logit sampler
# --------------------------------------------------------------------------

@torch.no_grad()
def sample_learned_prior(models: list[dfm.TinyDFM],
                         lam: np.ndarray,
                         num_samples: int,
                         args: argparse.Namespace,
                         rng: np.random.Generator,
                         final_mode: str = "sample") -> np.ndarray:
    chunks = []
    for start in range(0, num_samples, args.sampler_batch_size):
        bsz = min(args.sampler_batch_size, num_samples - start)
        chunks.append(_sample_learned_chunk(models, lam, args, rng, bsz,
                                            y_obs=None, final_mode=final_mode))
    return np.concatenate(chunks, axis=0)


@torch.no_grad()
def sample_learned_posterior(models: list[dfm.TinyDFM],
                             lam: np.ndarray,
                             C: np.ndarray,
                             y_obs: np.ndarray,
                             args: argparse.Namespace,
                             rng: np.random.Generator,
                             final_mode: str = "sample") -> np.ndarray:
    chunks = []
    for start in range(0, y_obs.shape[0], args.sampler_batch_size):
        y_chunk = y_obs[start:start + args.sampler_batch_size]
        chunks.append(_sample_learned_chunk(models, lam, args, rng, y_chunk.shape[0],
                                            y_obs=y_chunk, C=C,
                                            final_mode=final_mode))
    return np.concatenate(chunks, axis=0)


@torch.no_grad()
def _sample_learned_chunk(models: list[dfm.TinyDFM],
                          lam: np.ndarray,
                          args: argparse.Namespace,
                          rng: np.random.Generator,
                          batch_size: int,
                          y_obs: np.ndarray | None,
                          C: np.ndarray | None = None,
                          final_mode: str = "sample") -> np.ndarray:
    """Approximate denoising sampler.

    At each time level, compose the experts' predicted clean-token logits under
    lambda. For posterior sampling, add the log channel likelihood. A clean
    proposal is sampled, then re-noised to the next time level. The final step
    returns either a sample or an argmax MAP approximation.
    """
    device = args.device
    V = models[0].vocab_size
    L = lam.shape[0]
    E = len(models)
    if final_mode not in {"sample", "map"}:
        raise ValueError(f"unknown final_mode: {final_mode}")

    x_ctx = torch.as_tensor(rng.integers(0, V, size=(batch_size, L)),
                            dtype=torch.long, device=device)
    lam_t = torch.as_tensor(lam, dtype=torch.float32, device=device)       # [L, E]
    y_t = None
    logC_t = None
    if y_obs is not None:
        if C is None:
            raise ValueError("C is required for posterior sampling")
        y_t = torch.as_tensor(y_obs, dtype=torch.long, device=device)
        logC = np.full_like(C, -1e9, dtype=np.float32)
        np.log(C, out=logC, where=C > 0.0)
        logC_t = torch.as_tensor(logC, dtype=torch.float32, device=device)

    for step in range(args.sampler_steps):
        t_now = (step + 0.5) / max(args.sampler_steps, 1)
        t_vec = torch.full((batch_size,), float(t_now), dtype=torch.float32,
                           device=device)
        logits = torch.stack([m(x_ctx, t_vec) for m in models], dim=2)    # [B,L,E,V]
        composed = (logits * lam_t[None, :, :, None]).sum(dim=2)          # [B,L,V]
        if y_t is not None:
            composed = composed + args.posterior_likelihood_scale * logC_t[y_t]
        composed = composed / max(args.sampler_temperature, 1e-6)

        last = step == args.sampler_steps - 1
        if last and final_mode == "map":
            x_clean = composed.argmax(dim=-1)
        else:
            probs = torch.softmax(composed, dim=-1).reshape(-1, V)
            x_clean = torch.multinomial(probs, 1).reshape(batch_size, L)

        if last:
            return x_clean.cpu().numpy()

        next_t = (step + 1.0) / max(args.sampler_steps, 1)
        x0 = torch.randint(0, V, x_clean.shape, device=device)
        keep = torch.rand(x_clean.shape, device=device) < next_t
        x_ctx = torch.where(keep, x_clean, x0)

    raise RuntimeError("sampler loop did not return")


# --------------------------------------------------------------------------
# NELBO-gap recovery
# --------------------------------------------------------------------------

def recover_by_nelbo_gaps(models: list[dfm.TinyDFM],
                          log_q: np.ndarray,
                          C: np.ndarray,
                          y_data: np.ndarray,
                          args: argparse.Namespace,
                          rng_seed: int,
                          scale: np.ndarray,
                          sampler: str,
                          lam_star: np.ndarray | None = None) -> tuple[np.ndarray, list[dict]]:
    """Multiplicative-weights evidence ascent using DFM NELBO gaps.

    sampler='exact' is the Stage-2 scoring-only baseline. sampler='learned'
    uses the composed-logit DFM prior and posterior sampler.
    """
    if sampler not in {"exact", "learned"}:
        raise ValueError(f"unknown sampler: {sampler}")
    rng = np.random.default_rng(rng_seed)
    torch.manual_seed(rng_seed)

    E, V = log_q.shape
    L = y_data.shape[1]
    N = y_data.shape[0]
    sc = scale if args.calibration == "zscore" else np.ones(E)

    lam = np.full((L, E), 1.0 / E, dtype=np.float64)
    hist: list[dict] = []
    for it in range(1, (args.scoring_iters if sampler == "exact" else args.full_iters) + 1):
        if sampler == "exact":
            x_prior = cl.generate_clean(log_q, lam, args.recover_batch, rng)
            idx = rng.integers(0, N, size=args.recover_batch)
            x_post = sample_posterior_exact(log_q, lam, C, y_data[idx], rng)
        else:
            x_prior = sample_learned_prior(models, lam, args.recover_batch, args, rng)
            idx = rng.integers(0, N, size=args.recover_batch)
            x_post = sample_learned_posterior(models, lam, C, y_data[idx], args, rng)

        prior_nelbo = score_models_per_position(models, x_prior, args)
        post_nelbo = score_models_per_position(models, x_post, args)
        g = (prior_nelbo - post_nelbo) / sc[None, :]

        # Multiplicative weights: lambda_new proportional to lambda_old exp(eta g).
        lam = _softmax_rows(np.log(lam + 1e-12) + args.recover_lr * g)

        if it == 1 or it % args.trace_every == 0 or it == (
                args.scoring_iters if sampler == "exact" else args.full_iters):
            rec = {
                "iter": it,
                "mean_abs_gap": float(np.mean(np.abs(g))),
                "lambda_A_mean": float(lam[:, 0].mean()),
            }
            if lam_star is not None:
                rec["lambda_A_mae"] = float(np.mean(np.abs(lam[:, 0] - lam_star[:, 0])))
            hist.append(rec)
    return lam, hist


def score_models_per_position(models: list[dfm.TinyDFM],
                              x: np.ndarray,
                              args: argparse.Namespace) -> np.ndarray:
    return np.stack([
        dfm.per_position_nelbo(m, x, args.n_time_samples, args.device).mean(axis=0)
        for m in models
    ], axis=1)


def _softmax_rows(theta: np.ndarray) -> np.ndarray:
    z = theta - theta.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------
# Training / checkpointing
# --------------------------------------------------------------------------

def load_or_train_model(name: str,
                        train: np.ndarray,
                        val: np.ndarray,
                        args: argparse.Namespace,
                        rng: np.random.Generator) -> tuple[dfm.TinyDFM, list, list, bool]:
    ckpt_dir = Path(args.out_dir) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{name}_{checkpoint_key(args)}.pt"

    init_seed = args.seed + (101 if name.endswith("_A") else 202)
    torch.manual_seed(init_seed)
    model = dfm.TinyDFM(args.vocab_size, args.seq_len,
                        args.d_model, args.n_layers, args.n_heads)
    if args.reuse_models and ckpt_path.exists():
        payload = torch.load(ckpt_path, map_location=args.device, weights_only=False)
        model.load_state_dict(payload["state_dict"])
        model.to(args.device).eval()
        return model, payload["train_hist"], payload["val_hist"], True

    print(f"training {name} ...")
    train_h, val_h = dfm.train_dfm(model, train, val, args.train_steps,
                                   args.batch_size, args.lr, args.device, rng=rng)
    torch.save({
        "state_dict": model.state_dict(),
        "train_hist": train_h,
        "val_hist": val_h,
        "config": checkpoint_config(args),
    }, ckpt_path)
    return model, train_h, val_h, False


def checkpoint_key(args: argparse.Namespace) -> str:
    raw = json.dumps(checkpoint_config(args), sort_keys=True).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


def checkpoint_config(args: argparse.Namespace) -> dict:
    keys = [
        "seed", "num_train", "num_val", "seq_len", "vocab_size", "separation",
        "train_steps", "batch_size", "lr", "d_model", "n_layers", "n_heads",
    ]
    return {k: getattr(args, k) for k in keys}


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def learned_prior_diagnostics(models: list[dfm.TinyDFM],
                              log_q: np.ndarray,
                              args: argparse.Namespace,
                              rng: np.random.Generator) -> dict:
    L = args.seq_len
    fields = {
        "A": np.tile([1.0, 0.0], (L, 1)),
        "B": np.tile([0.0, 1.0], (L, 1)),
        "fusion": np.tile([0.5, 0.5], (L, 1)),
    }
    out = {}
    for name, lam in fields.items():
        x = sample_learned_prior(models, lam, args.sampler_eval_samples, args, rng)
        empirical = np.bincount(x.ravel(), minlength=args.vocab_size).astype(np.float64)
        empirical = empirical / empirical.sum()
        exact = cl.composed_pi(lam[:1], log_q)[0]
        out[name] = {
            "kl_empirical_to_exact": categorical_kl(empirical, exact),
            "exact_entropy": float(-(exact * np.log(exact + 1e-12)).sum()),
            "empirical_entropy": float(-(empirical * np.log(empirical + 1e-12)).sum()),
            "group_mass_empirical": group_masses(empirical),
            "group_mass_exact": group_masses(exact),
        }
    return out


def group_masses(p: np.ndarray) -> dict:
    ids = cl.group_ids(len(p))
    return {
        "A": float(p[ids == 0].sum()),
        "B": float(p[ids == 1].sum()),
        "S": float(p[ids == 2].sum()),
    }


def categorical_kl(p: np.ndarray, q: np.ndarray) -> float:
    eps = 1e-12
    return float(np.sum(p * (np.log(p + eps) - np.log(q + eps))))


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(x.ravel(), y.ravel())[0, 1])


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    return obj


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> None:
    start_time = time.perf_counter()
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    V, L, N = args.vocab_size, args.seq_len, args.num_samples
    log_q = cl.build_experts(V, high=args.separation, med=0.0, low=-args.separation)
    lam_star = cl.true_lambda(L, args.pattern)

    field_A = np.tile([1.0, 0.0], (L, 1))
    field_B = np.tile([0.0, 1.0], (L, 1))
    field_F = np.tile([0.5, 0.5], (L, 1))

    nt = args.num_train + args.num_val
    corpusA = cl.generate_clean(log_q, field_A, nt, rng)
    corpusB = cl.generate_clean(log_q, field_B, nt, rng)
    trainA, valA = corpusA[:args.num_train], corpusA[args.num_train:]
    trainB, valB = corpusB[:args.num_train], corpusB[args.num_train:]

    x_clean = cl.generate_clean(log_q, lam_star, N, rng)
    C = cl.channel_matrix(args.corruption_type, V, args.corruption_rate)
    y = cl.corrupt(x_clean, args.corruption_type, V, args.corruption_rate, rng)
    counts = cl.observed_counts(y, C.shape[0])

    modelA, trainA_h, valA_h, reusedA = load_or_train_model(
        "dfm_A", trainA, valA, args, np.random.default_rng(args.seed + 1001))
    modelB, trainB_h, valB_h, reusedB = load_or_train_model(
        "dfm_B", trainB, valB, args, np.random.default_rng(args.seed + 1002))
    models = [modelA, modelB]

    torch.manual_seed(args.seed + 2001)
    samp = {
        "A": valA,
        "B": valB,
        "fusion": cl.generate_clean(log_q, field_F, args.num_val,
                                    np.random.default_rng(args.seed + 2002)),
    }
    cross = {
        st: [float(dfm.per_sequence_nelbo(models[i], samp[st],
                                          args.n_time_samples, args.device).mean())
             for i in range(2)]
        for st in samp
    }
    gate_A = cross["A"][0] < cross["A"][1]
    gate_B = cross["B"][1] < cross["B"][0]

    torch.manual_seed(args.seed + 2003)
    own_nelbo = [
        dfm.per_position_nelbo(models[i], (valA if i == 0 else valB),
                               args.n_time_samples, args.device)
        for i in range(2)
    ]
    cal_std = np.array([nl.std() + 1e-8 for nl in own_nelbo])

    eval_set = np.concatenate([samp["A"], samp["B"], samp["fusion"]], axis=0)
    corr = []
    torch.manual_seed(args.seed + 2004)
    for i in range(2):
        nelbo = dfm.per_position_nelbo(models[i], eval_set,
                                       args.n_time_samples, args.device)
        exact_nll = -log_q[i][eval_set]
        corr.append(pearson(nelbo, exact_nll))

    lam_exact, _, _ = cl.recover_grid(log_q, counts, C, args.num_grid)
    lam_scoring, hist_scoring = recover_by_nelbo_gaps(
        models, log_q, C, y, args, args.seed + 11, cal_std, "exact", lam_star)
    lam_full, hist_full = recover_by_nelbo_gaps(
        models, log_q, C, y, args, args.seed + 23, cal_std, "learned", lam_star)

    lam_fields = {
        "oracle (lambda_star)": lam_star,
        "exact evidence": lam_exact,
        "DFM scoring-only exact sampling": lam_scoring,
        "full DFM learned sampling": lam_full,
        "equal [0.5,0.5]": field_F,
        "expert A only": field_A,
        "expert B only": field_B,
    }
    lambda_mae = {
        name: float(np.mean(np.abs(lam[:, 0] - lam_star[:, 0])))
        for name, lam in lam_fields.items()
    }
    exact_map_acc = {
        name: cl.token_accuracy(cl.reconstruct_map(log_q, lam, C, y), x_clean)
        for name, lam in lam_fields.items()
    }

    recon_n = min(args.recon_learned_samples, N)
    recon_rng = np.random.default_rng(args.seed + 101)
    xhat_full_map = sample_learned_posterior(
        models, lam_full, C, y[:recon_n], args, recon_rng, final_mode="map")
    xhat_full_sample = sample_learned_posterior(
        models, lam_full, C, y[:recon_n], args, recon_rng, final_mode="sample")
    learned_recon_acc = {
        "full DFM posterior MAP approx": cl.token_accuracy(xhat_full_map, x_clean[:recon_n]),
        "full DFM posterior sample": cl.token_accuracy(xhat_full_sample, x_clean[:recon_n]),
    }

    sampler_diag = learned_prior_diagnostics(models, log_q, args,
                                             np.random.default_rng(args.seed + 303))

    _plot_training(args, trainA_h, trainB_h)
    _plot_cross_domain(args, cross)
    _plot_recovery(args, lam_star, lam_exact, lam_scoring, lam_full)
    _plot_error(args, lam_star, lam_scoring, lam_full)
    _plot_recovery_trace(args, hist_scoring, hist_full)
    _plot_recon(args, exact_map_acc, learned_recon_acc)
    _plot_sampler_diag(args, sampler_diag)

    runtime_sec = time.perf_counter() - start_time
    summary = {
        "stage": "stage3_full_learned_dfm_composition",
        "approximation_notes": [
            "DFM NELBO is used as a relative score, not an exact log-likelihood.",
            "Learned prior/posterior samples come from an approximate composed-logit denoising sampler.",
            "Exact evidence and exact-MAP reconstruction are toy references, not available in real DFM settings.",
        ],
        "config": vars(args),
        "runtime_sec": runtime_sec,
        "model_reused": {"DFM-A": reusedA, "DFM-B": reusedB},
        "training_final_ce": {
            "DFM-A": {"train": float(trainA_h[-1][1]), "val": float(valA_h[-1][1])},
            "DFM-B": {"train": float(trainB_h[-1][1]), "val": float(valB_h[-1][1])},
        },
        "specialization_gate": {
            "scores": cross,
            "DFM-A_favors_A": bool(gate_A),
            "DFM-B_favors_B": bool(gate_B),
            "pass": bool(gate_A and gate_B),
        },
        "nelbo_exact_nll_correlation": {"DFM-A": corr[0], "DFM-B": corr[1]},
        "lambda_A_mae": lambda_mae,
        "reconstruction_accuracy_exact_map_decoder": exact_map_acc,
        "reconstruction_accuracy_learned_posterior": learned_recon_acc,
        "learned_prior_sampler_diagnostics": sampler_diag,
        "recovery_history": {
            "scoring_only_exact_sampling": hist_scoring,
            "full_dfm_learned_sampling": hist_full,
        },
        "outputs": [
            "full_dfm_training_curves.png",
            "full_dfm_cross_domain_scores.png",
            "full_dfm_lambda_recovery.png",
            "full_dfm_lambda_error.png",
            "full_dfm_recovery_trace.png",
            "full_dfm_recon_accuracy_bars.png",
            "full_dfm_prior_sampler_diagnostics.png",
            "summary.json",
            "full_dfm_results.npz",
        ],
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(to_jsonable(summary), fh, indent=2, sort_keys=True)
    np.savez(os.path.join(args.out_dir, "full_dfm_results.npz"),
             lam_star=lam_star, lam_exact=lam_exact,
             lam_scoring=lam_scoring, lam_full=lam_full,
             x_clean=x_clean, y=y)

    _print_summary(args, runtime_sec, reusedA, reusedB, trainA_h, valA_h,
                   trainB_h, valB_h, cross, gate_A, gate_B, corr, lambda_mae,
                   exact_map_acc, learned_recon_acc, sampler_diag)


# --------------------------------------------------------------------------
# Console / plots
# --------------------------------------------------------------------------

def _print_summary(args, runtime_sec, reusedA, reusedB, trainA_h, valA_h,
                   trainB_h, valB_h, cross, gate_A, gate_B, corr, lambda_mae,
                   exact_map_acc, learned_recon_acc, sampler_diag) -> None:
    print("=" * 76)
    print("Stage 3: full learned tiny-DFM composition")
    print("=" * 76)
    print(f"device={args.device}  runtime={runtime_sec:.1f}s  "
          f"V={args.vocab_size}  L={args.seq_len}  N={args.num_samples}")
    print(f"pattern={args.pattern}  corruption={args.corruption_type}@{args.corruption_rate}  "
          f"sep={args.separation}")
    print(f"train_steps={args.train_steps}  sampler_steps={args.sampler_steps}  "
          f"NELBO_K={args.n_time_samples}  updater=multiplicative-weights")
    print(f"checkpoints reused: DFM-A={reusedA}  DFM-B={reusedB}")
    print("-" * 76)
    print("DFM final losses (mean token CE):")
    print(f"  DFM-A: train {trainA_h[-1][1]:.3f}  val {valA_h[-1][1]:.3f}")
    print(f"  DFM-B: train {trainB_h[-1][1]:.3f}  val {valB_h[-1][1]:.3f}")
    print("Specialization gate (per-sequence NELBO, lower = better):")
    print(f"  {'sample type':<14}{'by DFM-A':>12}{'by DFM-B':>12}")
    for st in ["A", "B", "fusion"]:
        print(f"  {st:<14}{cross[st][0]:>12.4f}{cross[st][1]:>12.4f}")
    print(f"  gate: A={gate_A}  B={gate_B}  => {'PASS' if gate_A and gate_B else 'FAIL'}")
    print(f"NELBO vs exact NLL correlation: DFM-A r={corr[0]:.3f}, DFM-B r={corr[1]:.3f}")
    print("-" * 76)
    print("Weight recovery MAE on lambda_A:")
    for name in ["exact evidence", "DFM scoring-only exact sampling",
                 "full DFM learned sampling", "equal [0.5,0.5]",
                 "expert A only", "expert B only"]:
        print(f"  {name:<36}{lambda_mae[name]:.4f}")
    print("Reconstruction token accuracy, exact MAP decoder:")
    for name in ["oracle (lambda_star)", "exact evidence",
                 "DFM scoring-only exact sampling", "full DFM learned sampling",
                 "equal [0.5,0.5]", "expert A only", "expert B only"]:
        print(f"  {name:<36}{exact_map_acc[name]:.4f}")
    print("Learned posterior reconstruction (full DFM sampler, approximate):")
    for name, val in learned_recon_acc.items():
        print(f"  {name:<36}{val:.4f}")
    print("Learned prior sampler KL(empirical || exact), constant fields:")
    for name in ["A", "B", "fusion"]:
        print(f"  {name:<8}{sampler_diag[name]['kl_empirical_to_exact']:.4f}")
    print("-" * 76)
    print(f"summary JSON and plots written to: {args.out_dir}")
    print("Note: full DFM sampling is composed-logit denoising, not an exact likelihood.")
    print("=" * 76)


def _plot_training(args, histA, histB) -> None:
    plt.figure(figsize=(7, 4.2))
    for hist, name, c in [(histA, "DFM-A", "tab:blue"),
                          (histB, "DFM-B", "tab:orange")]:
        s = [h[0] for h in hist]
        v = [h[1] for h in hist]
        plt.plot(s, v, "-o", ms=3, color=c, label=f"{name} train CE")
    plt.xlabel("training step")
    plt.ylabel("mean token cross-entropy")
    plt.title("Tiny DFM expert training")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "full_dfm_training_curves.png"), dpi=130)
    plt.close()


def _plot_cross_domain(args, cross) -> None:
    types = ["A", "B", "fusion"]
    byA = [cross[t][0] for t in types]
    byB = [cross[t][1] for t in types]
    x = np.arange(len(types))
    w = 0.38
    plt.figure(figsize=(7, 4.2))
    plt.bar(x - w / 2, byA, w, label="scored by DFM-A", color="tab:blue")
    plt.bar(x + w / 2, byB, w, label="scored by DFM-B", color="tab:orange")
    plt.xticks(x, [f"{t} samples" for t in types])
    plt.ylabel("per-sequence NELBO (lower = better)")
    plt.title("Specialization gate")
    plt.legend()
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "full_dfm_cross_domain_scores.png"), dpi=130)
    plt.close()


def _plot_recovery(args, lam_star, lam_exact, lam_scoring, lam_full) -> None:
    pos = np.arange(lam_star.shape[0])
    plt.figure(figsize=(9.5, 4.2))
    plt.plot(pos, lam_star[:, 0], "k-", lw=2.5, label="true lambda_A")
    plt.plot(pos, lam_exact[:, 0], "o-", ms=3, color="tab:green", alpha=0.7,
             label="exact evidence")
    plt.plot(pos, lam_scoring[:, 0], "x--", ms=4, color="tab:red",
             label="DFM scoring-only")
    plt.plot(pos, lam_full[:, 0], "s--", ms=3, color="tab:purple",
             label="full DFM learned sampling")
    plt.xlabel("position l")
    plt.ylabel("weight on expert A")
    plt.ylim(-0.05, 1.05)
    plt.title(f"Stage 3 weight recovery ({args.pattern}, "
              f"{args.corruption_type} r={args.corruption_rate})")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "full_dfm_lambda_recovery.png"), dpi=130)
    plt.close()


def _plot_error(args, lam_star, lam_scoring, lam_full) -> None:
    pos = np.arange(lam_star.shape[0])
    err_s = np.abs(lam_scoring[:, 0] - lam_star[:, 0])
    err_f = np.abs(lam_full[:, 0] - lam_star[:, 0])
    width = 0.42
    plt.figure(figsize=(9.5, 3.5))
    plt.bar(pos - width / 2, err_s, width, color="tab:red", alpha=0.7,
            label=f"scoring-only mean={err_s.mean():.3f}")
    plt.bar(pos + width / 2, err_f, width, color="tab:purple", alpha=0.7,
            label=f"full DFM mean={err_f.mean():.3f}")
    plt.xlabel("position l")
    plt.ylabel("|lambda_A_hat - lambda_A*|")
    plt.title("Per-position weight error")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "full_dfm_lambda_error.png"), dpi=130)
    plt.close()


def _plot_recovery_trace(args, hist_scoring, hist_full) -> None:
    plt.figure(figsize=(7, 4.2))
    for hist, name, color in [
        (hist_scoring, "scoring-only exact sampling", "tab:red"),
        (hist_full, "full DFM learned sampling", "tab:purple"),
    ]:
        x = [h["iter"] for h in hist]
        y = [h.get("lambda_A_mae", np.nan) for h in hist]
        plt.plot(x, y, "-o", ms=3, color=color, label=name)
    plt.xlabel("recovery iteration")
    plt.ylabel("MAE on lambda_A")
    plt.title("NELBO-gap recovery trace")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "full_dfm_recovery_trace.png"), dpi=130)
    plt.close()


def _plot_recon(args, exact_map_acc, learned_recon_acc) -> None:
    names = [
        "oracle (lambda_star)",
        "exact evidence",
        "DFM scoring-only exact sampling",
        "full DFM learned sampling",
        "equal [0.5,0.5]",
        "expert A only",
        "expert B only",
    ]
    vals = [exact_map_acc[n] for n in names]
    colors = ["tab:green", "tab:olive", "tab:red", "tab:purple",
              "tab:gray", "tab:blue", "tab:orange"]
    plt.figure(figsize=(10, 4.5))
    bars = plt.bar(range(len(names)), vals, color=colors)
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=8)
    learned_label = "full DFM posterior MAP approx"
    plt.axhline(learned_recon_acc[learned_label], color="tab:purple",
                ls="--", lw=1.5, label=f"learned posterior MAP {learned_recon_acc[learned_label]:.3f}")
    plt.xticks(range(len(names)), names, rotation=20, ha="right", fontsize=8)
    plt.ylabel("token reconstruction accuracy")
    plt.title("Reconstruction baselines")
    plt.ylim(0, min(1.0, max(max(vals), learned_recon_acc[learned_label]) + 0.08))
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "full_dfm_recon_accuracy_bars.png"), dpi=130)
    plt.close()


def _plot_sampler_diag(args, sampler_diag) -> None:
    names = ["A", "B", "fusion"]
    vals = [sampler_diag[n]["kl_empirical_to_exact"] for n in names]
    plt.figure(figsize=(6.5, 4))
    bars = plt.bar(names, vals, color=["tab:blue", "tab:orange", "tab:green"])
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=8)
    plt.ylabel("KL(empirical learned prior || exact toy prior)")
    plt.title("Learned prior sampler diagnostic")
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "full_dfm_prior_sampler_diagnostics.png"), dpi=130)
    plt.close()


if __name__ == "__main__":
    main()
