#!/usr/bin/env python
"""
P2 pilot: evidence-maximized local composition of the two fine-tuned FS-DFM
1.3B experts (prose, code) on mixed token windows, mask channel.

Per window:
  1. Recover the per-position field lambda_l by exponentiated-gradient ascent
     on the NELBO-gap evidence gradient (posterior particles minus prior
     particles, scored per position by each expert), with TV smoothing.
     Particles come from the composed-logit sampler (compose_sampler.decorrupt):
     posterior = visible tokens clamped, prior = nothing clamped.
  2. Decode the masked positions with a one-step composed argmax fill under
     several weight fields (methods) and score masked-token accuracy.

Methods: local_evidence, equal, global_learned (scalar EG on the pooled
gradient), prose_only, code_only, best_single_evidence, oracle_labels,
shuffled_positions (causality control).

Shardable: --shard k --num-shards n processes every n-th window; a merge pass
(--merge) combines shard outputs into metrics.json and lambda_arrays.npz.

Run (one GPU per shard):
    python p2_pilot.py --eval .../eval_p2.pt --out-dir .../runs/p2 --shard 0 --num-shards 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve()
CODE_ROOT = HERE.parents[1]                    # the directory holding localcomp/
sys.path.insert(0, str(CODE_ROOT))

# Expert checkpoints are expected at <code root>/checkpoints/experts/. Set
# LOCALCOMP_CHECKPOINTS to keep them on a scratch filesystem instead.
CHECKPOINT_DIR = Path(os.environ.get("LOCALCOMP_CHECKPOINTS",
                                     CODE_ROOT / "checkpoints")) / "experts"

from localcomp.experts.pretrained import (  # noqa: E402
    load_fsdfm_model, LogitsModel, get_path, make_source_distribution,
    GPT2_VOCAB_SIZE,
)
from localcomp.composition import ComposedProbs, decorrupt  # noqa: E402
from localcomp.energies import per_position_nelbo  # noqa: E402
from localcomp.evidence import recover_field  # noqa: E402

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", default="prose,code",
                    help="two expert names, prose-like first; expects"
                         " checkpoints/experts/<name>_expert_512.pth")
    ap.add_argument("--eval", default=str(HERE.parents[1] / "data" / "eval_p2.pt"))
    ap.add_argument("--out-dir", default=str(HERE.parents[1] / "runs" / "p2"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true", help="merge shard outputs")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--particles", type=int, default=16)
    ap.add_argument("--sampler-steps", type=int, default=8)
    ap.add_argument("--k-time", type=int, default=2)
    ap.add_argument("--eta", type=float, default=0.5)
    ap.add_argument("--tv", type=float, default=0.3, help="smoothing strength")
    ap.add_argument("--tv-width", type=int, default=2)
    ap.add_argument("--max-windows", type=int, default=10**9)
    ap.add_argument("--particle-chunk", type=int, default=0,
                    help="evaluate the particles in sub-batches of this size. The"
                         " particle budget is unchanged; only peak memory drops."
                         " 0 (the default) evaluates them in one batch.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--global-independent", action="store_true",
                    help="also compute an independent constrained global weight with "
                         "its own particles and updates, decoded under the shared noise")
    return ap.parse_args()


@torch.no_grad()
def one_step_decode(composed, weights, clean, mask, t_frac, source, dev, x_src=None):
    """Argmax fill of masked positions from composed logits at one time.

    x_src fixes the masked-position source initialization. Passing the SAME x_src to
    every method makes the comparison paired in the decoding noise, not only in the
    field; without it each method would see a different uniform-source draw. If None
    we sample one (kept only for backward compatibility)."""
    y = clean.clone()
    if x_src is None:
        x_src = source.sample(tensor_size=clean.shape, device=dev)
    x_init = torch.where(mask, x_src, y)
    t = torch.full((clean.shape[0],), t_frac, device=dev)
    composed.set_weights(weights)
    composed.set_observation(None, 0.0)
    with torch.autocast("cuda", torch.float16):
        probs = composed(x_init, t)
    xhat = torch.where(mask, probs.argmax(-1), y)
    return xhat


def best_single_independent(y_obs, mask, composed, lms, path, source, a, dev):
    """Score each single expert (simplex vertex) with posterior particles drawn under
    that vertex alone, not under the local field. Returns the index of the vertex with
    the lowest own-posterior denoising score. Still an own-posterior NELBO selector,
    but arms-length: it does not reuse the local field's particles."""
    L = y_obs.shape[1]
    E = len(lms)
    scores = []
    for i in range(E):
        w = F.one_hot(torch.full((L,), i, device=dev), E).float()
        rep = y_obs.repeat(a.particles, 1)
        rep_mask = mask.repeat(a.particles, 1)
        post = decorrupt(composed, rep, rep_mask, source, path, w,
                         sampling_steps=a.sampler_steps, device=dev).samples
        scores.append(float(per_position_nelbo(lms[i], post, path, source,
                                               a.k_time, seed=a.seed).mean()))
    return int(min(range(E), key=lambda i: scores[i]))


def recover_global_independent(y_obs, mask, composed, lms, path, source, a, dev):
    """Independent constrained global weight lambda_ell = lambda: own initialization,
    own particles drawn under its own current global weight, own EG updates. Uses no
    information from the local field. Returns the broadcast field [L, E]."""
    L = y_obs.shape[1]
    E = len(lms)
    g_vec = torch.full((E,), 1.0 / E, device=dev)
    for it in range(a.iters):
        w = g_vec.view(1, E).expand(L, E).contiguous()
        rep = y_obs.repeat(a.particles, 1)
        rep_mask = mask.repeat(a.particles, 1)
        post = decorrupt(composed, rep, rep_mask, source, path, w,
                         sampling_steps=a.sampler_steps, device=dev).samples
        prior = decorrupt(composed, rep, torch.ones_like(rep_mask), source, path, w,
                          sampling_steps=a.sampler_steps, device=dev).samples
        gaps = []
        for lm in lms:
            n_post = per_position_nelbo(lm, post, path, source, a.k_time, seed=a.seed + it)
            n_prior = per_position_nelbo(lm, prior, path, source, a.k_time, seed=a.seed + it)
            gaps.append(n_prior.mean(0) - n_post.mean(0))
        g = torch.stack(gaps, -1).mean(0)                   # pool over positions
        g_vec = g_vec * torch.exp(a.eta * g)
        g_vec = g_vec / g_vec.sum().clamp_min(1e-8)
    return g_vec.view(1, E).expand(L, E).contiguous()


def main():
    a = parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if a.merge:
        merge(out)
        return

    dev = "cuda"
    data = torch.load(a.eval, weights_only=True)
    clean, mask, labels = data["clean_ids"], data["edit_mask"], data["labels"]
    rate = data["meta"]["rate"]
    block = data["meta"]["block"]

    experts = {n: CHECKPOINT_DIR / f"{n}_expert_512.pth"
               for n in a.experts.split(",")}
    for name, ckpt in experts.items():
        if not ckpt.exists():
            raise SystemExit(
                f"missing checkpoint for expert {name!r}: {ckpt}\n"
                f"Fine-tune it with scripts/finetune_expert.py, or point "
                f"LOCALCOMP_CHECKPOINTS at the directory that holds experts/.")
    lms = []
    for name, ckpt in experts.items():
        m = load_fsdfm_model(ckpt, which="teacher", source_kind="uniform",
                             device=dev, length=block)
        lms.append(LogitsModel(m))
        print(f"loaded {name}")
    composed = ComposedProbs(lms).to(dev)
    path = get_path(1.0)
    source = make_source_distribution("uniform", GPT2_VOCAB_SIZE)
    t_dec = 1.0 - rate

    results, fields = [], {}
    idxs = [i for i in range(min(clean.shape[0], a.max_windows))
            if i % a.num_shards == a.shard]
    for wi in idxs:
        t0 = time.time()
        c = clean[wi:wi + 1].to(dev)
        m = mask[wi:wi + 1].to(dev)
        lab = labels[wi].to(dev)

        w_local, w_global, post_means = recover_field(
            c, m, composed, lms, path, source, a, dev)

        E = len(lms)
        names = list(experts.keys())
        # labels index the first two experts (prose-like 0, code-like 1);
        # extra experts (e.g. a base generalist) get zero oracle weight.
        oracle = F.one_hot(lab, E).float()
        best_i = int(np.argmin(post_means))
        perm = torch.randperm(w_local.shape[0], generator=torch.Generator()
                              .manual_seed(a.seed + wi))
        methods = {
            "local_evidence": w_local,
            "global_learned": w_global.expand_as(w_local).contiguous(),
            "equal": torch.full_like(w_local, 1.0 / E),
            "best_single_evidence": F.one_hot(
                torch.full_like(lab, best_i), E).float(),
            "oracle_labels": oracle,
            "shuffled_positions": w_local[perm],
        }
        if a.global_independent:
            methods["global_independent"] = recover_global_independent(
                c, m, composed, lms, path, source, a, dev)
            bi_indep = best_single_independent(c, m, composed, lms, path, source, a, dev)
            methods["best_single_independent"] = F.one_hot(
                torch.full_like(lab, bi_indep), E).float()
        for i, nm in enumerate(names):
            methods[f"{nm}_only"] = F.one_hot(
                torch.full_like(lab, i), E).float()
        row = {"id": int(wi)}
        # One source initialization per window, shared across every method, so the
        # comparison is paired in the decoding noise, not only in the field. Seed the
        # RNG per window so the draw is reproducible and identical for all methods.
        torch.manual_seed(a.seed + wi)
        x_src_shared = source.sample(tensor_size=c.shape, device=dev)
        for name, wgt in methods.items():
            xhat = one_step_decode(composed, wgt, c, m, t_dec, source, dev, x_src=x_src_shared)
            acc = float((xhat[m] == c[m]).float().mean())
            row[name] = acc
        # field quality: does argmax lambda match the true label at masked pos?
        row["field_auroc_proxy"] = float(
            (w_local.argmax(-1) == lab).float().mean())
        if E > 2:
            am = w_local.argmax(-1)
            for i, nm in enumerate(names):
                row[f"argmax_share_{nm}"] = float((am == i).float().mean())
        row["seconds"] = round(time.time() - t0, 1)
        results.append(row)
        fields[f"w{wi}__local"] = w_local.cpu().numpy()
        fields[f"w{wi}__oracle"] = oracle.cpu().numpy()
        print(json.dumps(row), flush=True)

    with open(out / f"shard{a.shard}.json", "w") as f:
        json.dump(results, f, indent=1)
    np.savez(out / f"shard{a.shard}_fields.npz", **fields)
    print(f"shard {a.shard}: {len(results)} windows done")


def merge(out: Path):
    rows = []
    for p in sorted(out.glob("shard*.json")):
        rows.extend(json.load(open(p)))
    if not rows:
        print("nothing to merge")
        return
    keys = [k for k in rows[0] if k not in ("id", "seconds")]
    means = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    with open(out / "metrics.json", "w") as f:
        json.dump({"n_windows": len(rows), "means": means, "rows": rows}, f,
                  indent=1)
    fields = {}
    for p in sorted(out.glob("shard*_fields.npz")):
        d = np.load(p)
        fields.update({k: d[k] for k in d.files})
    np.savez(out / "lambda_arrays.npz", **fields)
    print(f"merged {len(rows)} windows")
    for k in sorted(means, key=means.get, reverse=True):
        print(f"  {k:<24} {means[k]:.4f}")


if __name__ == "__main__":
    main()
