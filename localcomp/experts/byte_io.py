"""Model construction, checkpoint save/load, and scheduler/source helpers.

Thin wrappers around the reusable ``dfm_text`` building blocks so the rest of
the experiment never touches ``sys.path`` directly.
"""

from __future__ import annotations

from pathlib import Path

import torch

from .. import runs as run_utils

run_utils.add_dfm_to_path()

from ..dfm_text.model import DFMTransformer  # noqa: E402
from ..dfm_text.path import MaskSource, denoising_loss, sample_xt  # noqa: E402
from ..dfm_text.scheduler import make_scheduler  # noqa: E402
from ..dfm_text.tokenizer import load_tokenizer  # noqa: E402

__all__ = [
    "DFMTransformer",
    "MaskSource",
    "denoising_loss",
    "sample_xt",
    "make_scheduler",
    "build_model",
    "build_scheduler",
    "save_expert",
    "load_expert",
]


def build_model(cfg: dict, dropout: float | None = None) -> DFMTransformer:
    """Instantiate a :class:`DFMTransformer` from a config dict."""
    return DFMTransformer(
        vocab_size=cfg["vocab_size"],
        block_size=cfg["block_size"],
        d_model=cfg["d_model"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        dropout=cfg.get("dropout", 0.1) if dropout is None else dropout,
    )


def build_scheduler(cfg: dict):
    return make_scheduler(
        cfg.get("scheduler", "poly"),
        power=cfg.get("scheduler_power", 1.0),
        eps=cfg.get("t_eps", 1e-4),
    )


def save_expert(path: str | Path, model, optimizer, tokenizer, config: dict, step: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "tokenizer": tokenizer.state_dict(),
            "config": config,
            "step": step,
        },
        str(path),
    )


def load_expert(path: str | Path, device: str = "cpu", eval_mode: bool = True):
    """Load an expert checkpoint. Returns ``(model, tokenizer, config, scheduler)``."""
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    cfg = ckpt["config"]
    tokenizer = load_tokenizer(ckpt["tokenizer"])
    model = build_model(cfg, dropout=0.0).to(device)
    model.load_state_dict(ckpt["model"])
    if eval_mode:
        model.eval()
    scheduler = build_scheduler(cfg)
    return model, tokenizer, cfg, scheduler
