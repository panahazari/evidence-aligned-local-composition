#!/usr/bin/env python
"""
Fair local-adaptive baseline routers and adapted test-time fusion baselines,
evaluated with the identical decoder.

Each method sets per-position weights from the SAME two frozen experts and the
same corrupted input the evidence field used; only the weight rule differs:

  demix_router     softmax over experts of -beta * NELBO on the visible
                   context (Bayesian responsibility routing, DEMix-style)
  raw_local_loss   one-hot argmin of the same NELBO (no evidence machinery)
  entropy_router   route to the expert with lower predictive entropy
  hmm_router       2-state sticky HMM, emissions = -NELBO, Viterbi regimes

Adapted fusion baselines (global weights from the visible tokens only, since
the corrupted positions of the context carry no evidence about expert fit):

  packllm_sim          PackLLM-sim (Mavromatis et al., 2024): one global
                       weight per window, softmax over experts of the mean
                       visible-token score at a fixed temperature.
  packllm_opt          PackLLM-opt: greedy fusion; experts ordered by
                       individual visible score, each next expert mixed in by
                       a line search that minimizes the composed weighted-
                       logit model's visible-token cross-entropy on the same
                       cached noisings.
  best_single_marginal one-hot on the expert with the best mean visible-token
                       score (marginal-evidence selection in the spirit of
                       evidence-based model selection).

All fields get the same TV smoothing and the same one-step decoder as the
evidence field, so the comparison isolates the weight rule.

    python p4_baselines.py --eval .../eval_p3.pt --out .../runs/p3/baselines.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path as _P
_LOCALCOMP_ROOT = _P(__file__).resolve().parents[1]
sys.path.insert(0, str(_LOCALCOMP_ROOT))
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parent))

from localcomp.experts.pretrained import (  # noqa: E402
    load_fsdfm_model, LogitsModel, get_path, make_source_distribution,
    GPT2_VOCAB_SIZE,
)
from localcomp.composition import ComposedProbs  # noqa: E402
from localcomp.energies import per_position_nelbo  # noqa: E402
from pretrained_experts import one_step_decode, smooth  # noqa: E402

REPO = HERE.parents[4]


@torch.no_grad()
def nelbo_with_cache(lms, y_ctx, path, source, K, seed):
    """Per-expert per-position NELBO on ``y_ctx`` plus cached per-time expert
    logits for re-scoring candidate global mixtures on identical noisings.

    Reproduces the exact RNG stream of ``p2_pilot.per_position_nelbo`` (one
    ``manual_seed(seed)`` then K rounds of t/x0/path draws), so the scores
    match what the router baselines used before, per expert.

    Returns ``(nelbo [L, E], cache)`` with cache a list over time samples of
    ``[E, L, V]`` fp16 logits.
    """
    B, L = y_ctx.shape
    E = len(lms)
    acc = torch.zeros(L, E, device=y_ctx.device)
    cache = []
    torch.manual_seed(seed)
    for k in range(K):
        tval = (k + float(torch.rand(()))) / K
        tval = min(max(tval, 1e-3), 1 - 1e-3)
        t = torch.full((B,), tval, device=y_ctx.device)
        x0 = source.sample_like(y_ctx)
        x_t = path.sample(t=t, x_0=x0, x_1=y_ctx).x_t
        raw = []
        for lm in lms:
            with torch.autocast("cuda", torch.float16):
                raw.append(lm(x_t, t)[0])                     # [L, V]
        # cache in fp16 (memory); score from the raw logits so the router
        # scores match per_position_nelbo bit for bit
        cache.append(torch.stack([r.half() for r in raw]))
        ce = torch.stack(
            [F.cross_entropy(r.float(), y_ctx[0], reduction="none")
             for r in raw], dim=-1)                           # [L, E]
        acc += ce
    return acc / K, cache


def composed_visible_ce(cache, y_ctx, vis, w):
    """Visible-token CE of the w-weighted composed logits on the cached
    noisings; matches the deployed weighted-logit composition."""
    tot = 0.0
    for logits in cache:
        comp = (logits.float() * w[:, None, None]).sum(0)     # [L, V]
        ce = F.cross_entropy(comp, y_ctx[0], reduction="none")
        tot += float(ce[vis].mean())
    return tot / len(cache)


def packllm_opt_weights(cache, y_ctx, vis, mean_vis_score, grid=None):
    """Greedy PackLLM-opt over the expert simplex."""
    E = mean_vis_score.shape[0]
    device = mean_vis_score.device
    if grid is None:
        grid = np.linspace(0.05, 0.95, 19)
    order = torch.argsort(mean_vis_score, descending=True).tolist()
    w = torch.zeros(E, device=device)
    w[order[0]] = 1.0
    best = composed_visible_ce(cache, y_ctx, vis, w)
    for j in order[1:]:
        e_j = torch.zeros(E, device=device)
        e_j[j] = 1.0
        cand_w = None
        for a in grid:
            cand = (1.0 - float(a)) * w + float(a) * e_j
            ce = composed_visible_ce(cache, y_ctx, vis, cand)
            if ce < best:
                cand_w, best = cand, ce
        if cand_w is not None:
            w = cand_w
    return w, best


def viterbi_two_state(logem, p_stay=0.95):
    """logem [L, 2] log-emissions -> hard state path [L]."""
    L = logem.shape[0]
    lt = np.log(np.array([[p_stay, 1 - p_stay], [1 - p_stay, p_stay]]))
    dp = np.zeros((L, 2))
    bp = np.zeros((L, 2), dtype=int)
    dp[0] = logem[0]
    for l in range(1, L):
        cand = dp[l - 1][:, None] + lt
        bp[l] = cand.argmax(0)
        dp[l] = cand.max(0) + logem[l]
    states = np.zeros(L, dtype=int)
    states[-1] = dp[-1].argmax()
    for l in range(L - 2, -1, -1):
        states[l] = bp[l + 1, states[l + 1]]
    return states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", default="prose,code",
                    help="two expert names, prose-like first; expects"
                         " checkpoints/experts/<name>_expert_512.pth")
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k-time", type=int, default=4)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--pack-temp", type=float, default=0.1,
                    help="packllm_sim softmax temperature (nats/token)")
    ap.add_argument("--tv", type=float, default=0.3)
    ap.add_argument("--tv-width", type=int, default=2)
    ap.add_argument("--max-windows", type=int, default=10**9)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    dev = "cuda"

    data = torch.load(args.eval, weights_only=True)
    clean, mask, labels = data["clean_ids"], data["edit_mask"], data["labels"]
    rate, block = data["meta"]["rate"], data["meta"]["block"]
    t_dec = 1.0 - rate

    experts = {n: REPO / "checkpoints" / "experts" / f"{n}_expert_512.pth"
               for n in args.experts.split(",")}
    lms = []
    for name, ckpt in experts.items():
        m = load_fsdfm_model(ckpt, which="teacher", source_kind="uniform",
                             device=dev, length=block)
        lms.append(LogitsModel(m))
        print(f"loaded {name}", flush=True)
    composed = ComposedProbs(lms).to(dev)
    path = get_path(1.0)
    source = make_source_distribution("uniform", GPT2_VOCAB_SIZE)

    N = min(clean.shape[0], args.max_windows)
    rows = []
    for wi in range(N):
        t0 = time.time()
        c = clean[wi:wi + 1].to(dev)
        m = mask[wi:wi + 1].to(dev)
        torch.manual_seed(args.seed + wi)
        y_ctx = torch.where(m, source.sample(tensor_size=c.shape, device=dev), c)

        # per-position expert fit on the visible context (+ cached logits so
        # the fusion baselines can re-score candidate mixtures on the same
        # noisings); the RNG stream matches per_position_nelbo exactly
        nelbo, cache = nelbo_with_cache(lms, y_ctx, path, source, args.k_time,
                                        seed=args.seed + wi)
        s = -nelbo                                        # [L, E], higher=better

        # adapted fusion baselines: weights from VISIBLE tokens only
        vis = ~m[0]                                       # [L]
        mean_vis = s[vis].mean(0)                         # [E]
        lam_sim = torch.softmax(mean_vis / args.pack_temp, -1)
        lam_opt, opt_ce = packllm_opt_weights(cache, y_ctx, vis, mean_vis)
        del cache

        # predictive entropy per expert at the decode time
        t = torch.full((1,), t_dec, device=dev)
        ent = []
        for lm in lms:
            with torch.no_grad(), torch.autocast("cuda", torch.float16):
                p = torch.softmax(lm(y_ctx, t).float(), -1)[0]
            ent.append(-(p * p.clamp_min(1e-9).log()).sum(-1))  # [L]
        ent = torch.stack(ent, -1)                             # [L, E]

        L = s.shape[0]
        fields = {
            "demix_router": torch.softmax(args.beta * s, -1),
            "raw_local_loss": F.one_hot(s.argmax(-1), len(lms)).float(),
            "entropy_router": F.one_hot(ent.argmin(-1), len(lms)).float(),
            "hmm_router": F.one_hot(
                torch.tensor(viterbi_two_state(s.cpu().numpy()), device=dev),
                len(lms)).float(),
            "packllm_sim": lam_sim[None].expand(L, -1).contiguous(),
            "packllm_opt": lam_opt[None].expand(L, -1).contiguous(),
            "best_single_marginal": F.one_hot(
                mean_vis.argmax(), len(lms)).float()[None]
                .expand(L, -1).contiguous(),
        }
        row = {"id": int(wi),
               "packllm_opt_lambda": [round(float(x), 4) for x in lam_opt],
               "packllm_opt_visible_ce": round(opt_ce, 4)}
        for name, w in fields.items():
            w = smooth(w, args.tv, args.tv_width)
            xhat = one_step_decode(composed, w, c, m, t_dec, source, dev)
            row[name] = float((xhat[m] == c[m]).float().mean())
            lab = labels[wi].to(dev)
            row[name + "_field_match"] = float((w.argmax(-1) == lab).float().mean())
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        if wi % 16 == 0:
            print(json.dumps(row), flush=True)

    keys = [k for k in rows[0]
            if k not in ("id", "seconds", "packllm_opt_lambda",
                         "packllm_opt_visible_ce")]
    means = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"n_windows": len(rows), "means": means, "rows": rows}, f,
                  indent=1)
    print("means:", json.dumps(means, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
