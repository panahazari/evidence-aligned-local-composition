#
# Shared utilities for the constrained-composition decorruption experiments.
#
# This module is the single place that knows how to talk to Apple's FS-DFM repo
# (https://github.com/apple/ml-fs-dfm). FS-DFM is NOT a HuggingFace Transformers
# model: it is a discrete flow-matching language model whose network is an
# x-prediction denoiser returning posterior *logits* p_{1|t}(x_1 | x_t, t) over
# the GPT-2 vocabulary. Sampling simulates a CTMC (jump process) from t=0
# (all-source) to t=1 (clean) using those posteriors.
#
# We deliberately bypass the repo's distributed (DDP) machinery and its
# Apple-internal hard-coded config paths; see notes inline.

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from omegaconf import OmegaConf

# --------------------------------------------------------------------------- #
# Repo wiring
# --------------------------------------------------------------------------- #
# Location of the vendored Apple repo (cloned at project root).
REPO_ROOT = Path(
    os.environ.get(
        "FSDFM_REPO",
        Path(__file__).resolve().parents[2] / "ml-fs-dfm",
    )
)
FS_DFM_DIR = REPO_ROOT / "fs_dfm"


def _ensure_paths() -> None:
    """Make `flow_matching` and the script-style `fs_dfm` modules importable.

    The `fs_dfm` package uses script-relative imports (e.g. `from model import
    Transformer`, `from logic import flow`), so its directory must be on sys.path.
    """
    for p in (str(REPO_ROOT), str(FS_DFM_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


_ensure_paths()

# Imports that depend on the paths above.
from flow_matching.path import MixtureDiscreteProbPath  # noqa: E402
from flow_matching.path.scheduler import PolynomialConvexScheduler  # noqa: E402
from model import Transformer  # noqa: E402  (fs_dfm/model)
from logic.flow import (  # noqa: E402  (fs_dfm/logic/flow.py)
    MaskedSourceDistribution,
    UniformSourceDistribution,
    get_source_distribution,
)

# GPT-2 vocab used by FS-DFM.
GPT2_VOCAB_SIZE = 50257


# --------------------------------------------------------------------------- #
# Tokenizer / path / source distribution
# --------------------------------------------------------------------------- #
def get_tokenizer():
    from transformers import GPT2TokenizerFast

    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def get_path(exponent: float = 1.0) -> MixtureDiscreteProbPath:
    """The mixture discrete probability path (polynomial convex scheduler)."""
    return MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=exponent))


def make_source_distribution(kind: str, vocab_size: int = GPT2_VOCAB_SIZE):
    """`kind` in {'mask', 'uniform'}; mask adds one token id == vocab_size."""
    return get_source_distribution(source_distribution=kind, vocab_size=vocab_size)


# --------------------------------------------------------------------------- #
# Checkpoint introspection
# --------------------------------------------------------------------------- #
@dataclass
class ModelDims:
    hidden_size: int
    n_blocks: int
    cond_dim: int
    vocab_plus: int  # embedding rows = vocab_size (+1 if masked source)
    has_student: bool
    has_teacher: bool
    has_dt: bool  # student is dt-conditioned
    n_heads: Optional[int] = None  # not inferable from weights; supplied/guessed
    length: int = 1024


_COMPILE_PREFIX = "_orig_mod."


def _strip_prefix(sd: dict) -> dict:
    """Drop the `_orig_mod.` prefix that torch.compile adds to state_dict keys."""
    if any(k.startswith(_COMPILE_PREFIX) for k in sd):
        return {
            (k[len(_COMPILE_PREFIX):] if k.startswith(_COMPILE_PREFIX) else k): v
            for k, v in sd.items()
        }
    return sd


def _infer_dims_from_state(state: dict) -> ModelDims:
    """Reconstruct the Transformer config from a saved state_dict.

    The official 1.3B checkpoint ships without its hydra config (the repo's
    eval.py hard-codes an Apple-internal path), so we recover the architecture
    from weight shapes instead. n_heads is recovered from the rotary buffer:
    rotary_emb.inv_freq has length head_dim/2, and head_dim = hidden / n_heads.
    """
    has_teacher = "teacher_model" in state
    has_student = "student_model" in state
    key = "teacher_model" if has_teacher else "student_model"
    sd = _strip_prefix(state[key])

    # vocab_embed.weight: [vocab(+1), hidden]
    vocab_plus, hidden = sd["vocab_embed.weight"].shape
    # cond_dim from the time embedder's final linear: [cond_dim, cond_dim]
    cond_dim = sd["time_embedding.mlp.2.weight"].shape[0]
    # count transformer blocks
    block_ids = {int(k.split(".")[1]) for k in sd if k.startswith("blocks.")}
    n_blocks = (max(block_ids) + 1) if block_ids else 0
    # n_heads from rotary inv_freq length (= head_dim / 2)
    n_heads = None
    if "rotary_emb.inv_freq" in sd:
        head_dim = 2 * sd["rotary_emb.inv_freq"].numel()
        n_heads = int(hidden) // int(head_dim)

    # whether the *student* sub-model is dt-conditioned
    has_dt = any(
        k.startswith("dt_embedding.")
        for k in _strip_prefix(state.get("student_model", {}))
    )

    return ModelDims(
        hidden_size=int(hidden),
        n_blocks=int(n_blocks),
        cond_dim=int(cond_dim),
        vocab_plus=int(vocab_plus),
        has_student=has_student,
        has_teacher=has_teacher,
        has_dt=has_dt,
        n_heads=n_heads,
    )


def introspect_checkpoint(path: str | os.PathLike) -> ModelDims:
    # mmap=True avoids materializing the whole (multi-GB) checkpoint in RAM; we
    # only touch the shapes/keys we need.
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    dims = _infer_dims_from_state(state)
    del state
    return dims


# Heads are not recoverable from weights. We pick the largest valid head count
# from a standard set such that hidden_size % n_heads == 0 and head_dim is even
# (rotary needs even head_dim). Override via cfg if you know the true value.
def _guess_n_heads(hidden_size: int, preferred=(16, 12, 24, 32, 8)) -> int:
    for h in preferred:
        if hidden_size % h == 0 and (hidden_size // h) % 2 == 0:
            return h
    # fallback: any divisor giving even head_dim
    for h in range(2, hidden_size + 1):
        if hidden_size % h == 0 and (hidden_size // h) % 2 == 0:
            return h
    raise ValueError(f"Cannot find valid n_heads for hidden_size={hidden_size}")


def build_model_config(
    dims: ModelDims,
    n_heads: Optional[int] = None,
    length: int = 1024,
    dropout: float = 0.0,
) -> OmegaConf:
    heads = n_heads or dims.n_heads or _guess_n_heads(dims.hidden_size)
    return OmegaConf.create(
        {
            "hidden_size": dims.hidden_size,
            "cond_dim": dims.cond_dim,
            "length": length,
            "n_blocks": dims.n_blocks,
            "n_heads": heads,
            "dropout": dropout,
            "compile": False,
        }
    )


# --------------------------------------------------------------------------- #
# DDP-free model loading
# --------------------------------------------------------------------------- #
def load_fsdfm_model(
    checkpoint_path: str | os.PathLike,
    which: str = "teacher",          # 'teacher' (DFM denoiser) or 'student' (few-step)
    source_kind: str = "uniform",    # README: official ckpts use uniform source
    device: str = "cuda",
    n_heads: Optional[int] = None,
    length: int = 1024,
    dtype: Optional[torch.dtype] = None,
    return_meta: bool = False,
):
    """Load a single FS-DFM sub-model (teacher or student) without DDP.

    Returns a plain `Transformer` in eval mode. `which='teacher'` gives the
    standard posterior denoiser (dt_conditioned=False); `which='student'` gives
    the dt-conditioned few-step model (its forward also needs a `dt` argument).
    """
    assert which in ("teacher", "student")
    # mmap=True so we don't pull the full multi-GB dict (teacher+student+ema+
    # optimizer) into RAM; load_state_dict below copies only the sub-model we use.
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    dims = _infer_dims_from_state(state)
    cfg_model = build_model_config(dims, n_heads=n_heads, length=length)

    masked = source_kind == "mask"
    vocab_size = GPT2_VOCAB_SIZE  # Transformer adds +1 internally if masked
    # Sanity: embedding rows must equal vocab(+1 if masked)
    expected = vocab_size + (1 if masked else 0)
    if dims.vocab_plus != expected:
        # Recover the true source kind from the checkpoint shape.
        masked = dims.vocab_plus == vocab_size + 1
        source_kind = "mask" if masked else "uniform"

    model = Transformer(
        config=cfg_model,
        vocab_size=vocab_size,
        masked=masked,
        dt_conditioned=(which == "student"),
    )
    key = f"{which}_model"
    if key not in state:
        raise KeyError(
            f"Checkpoint has no '{key}'. Available: {list(state.keys())}"
        )
    sd = _strip_prefix(state[key])  # teacher_model is torch.compile-prefixed
    missing, unexpected = model.load_state_dict(sd, strict=False)
    del state, sd

    model = model.to(device)
    if dtype is not None:
        model = model.to(dtype)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    if return_meta:
        return model, {
            "dims": dims,
            "cfg_model": cfg_model,
            "source_kind": source_kind,
            "masked": masked,
            "missing_keys": list(missing),
            "unexpected_keys": list(unexpected),
        }
    return model


# --------------------------------------------------------------------------- #
# Wrappers exposing the (x, t) -> probs / logits contract the solvers expect
# --------------------------------------------------------------------------- #
class LogitsModel(torch.nn.Module):
    """Adapter: forward(x, t, **extras) -> raw logits [B, L, V].

    The repo's solvers call `model(x=..., t=..., dt=...)` and expect the model
    to return *probabilities* (see logic/state.py:WrappedModel). For composition
    we need to combine in logit space, so we keep raw logits here and let the
    composed wrapper apply softmax once after summing.
    """

    def __init__(self, model: torch.nn.Module, dt_conditioned: bool = False):
        super().__init__()
        self.model = model
        self.dt_conditioned = dt_conditioned

    def forward(self, x, t, **extras):
        kwargs = {}
        if self.dt_conditioned:
            dt = extras.get("dt", None)
            if dt is None:
                raise ValueError("student (dt-conditioned) model requires 'dt'")
            kwargs["dt"] = dt
        return self.model(x_t=x, time=t, **kwargs).float()


class ProbsModel(torch.nn.Module):
    """Adapter matching WrappedModel: returns softmax(logits)."""

    def __init__(self, logits_model: LogitsModel):
        super().__init__()
        self.logits_model = logits_model

    def forward(self, x, t, **extras):
        return torch.softmax(self.logits_model(x, t, **extras), dim=-1)
