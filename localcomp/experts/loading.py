"""Loading and scoring byte-level experts.

``load_experts`` restores one checkpoint per domain and returns them frozen.
``best_single_by_evidence`` picks the simplex vertex whose own posterior
particles carry the lowest denoising score, which is the best-single-expert
baseline at byte scale.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

DEFAULT_LABELS = ("prose", "code", "config")

def load_experts(ckpt_paths: list[str], device: str):
    """Load m experts; assert block/vocab/mask consistency.

    Returns ``(models, tokenizer, cfg, scheduler)`` where ``cfg`` is the
    first expert's config (the shared geometry).
    """
    models, cfg0, tok0, sched0 = [], None, None, None
    for p in ckpt_paths:
        model, tok, cfg, sched = model_io.load_expert(p, device)
        if cfg0 is None:
            cfg0, tok0, sched0 = cfg, tok, sched
        else:
            for k in ("block_size", "vocab_size", "mask_id", "tokenizer"):
                if cfg.get(k) != cfg0.get(k):
                    raise SystemExit(
                        f"expert {p} disagrees on {k}: {cfg.get(k)} != {cfg0.get(k)}")
        models.append(model)
    return models, tok0, cfg0, sched0

@torch.no_grad()
def best_single_by_evidence(models, scheduler, mask_id: int, vocab_size: int,
                            y: torch.Tensor, edit_mask: torch.Tensor,
                            channel: dict, *, block_size: int, device: str,
                            sample_batch: int = 16, sampler_steps: int = 8,
                            n_time_samples: int = 4, rho: float = 1.0) -> tuple[int, list[float]]:
    """Pick the expert whose OWN posterior reconstruction it explains best.

    For each expert i, draw posterior samples under the vertex field e_i
    and score NELBO_i on them; the vertex with the lowest own-NELBO is the
    evidence-selected single prior (selection-only baseline; contrast with
    the composed interior the local field can reach).
    """
    E = len(models)
    L = block_size
    scores = []
    for i in range(E):
        lam = vertex_field(L, E, i)
        x_post = C.sample_composed(
            models, lam, sample_batch, L, mask_id, vocab_size,
            steps=sampler_steps, device=device, y=y, edit_mask=edit_mask,
            channel=channel, rho=rho, final_mode="sample",
        )
        nelbo = scoring.per_sequence_nelbo(
            models[i], x_post, scheduler, mask_id, n_time_samples).mean()
        scores.append(float(nelbo))
    return int(np.argmin(scores)), scores
