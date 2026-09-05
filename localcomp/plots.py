"""Matplotlib plotting helpers (Agg backend, writes PNGs)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_training_curves(path, hist: list[dict], title: str = "DFM expert training") -> None:
    steps = [h["step"] for h in hist]
    train = [h["train_ce"] for h in hist]
    val = [h.get("val_ce") for h in hist]
    plt.figure(figsize=(7, 4.2))
    plt.plot(steps, train, "-o", ms=3, label="train CE", color="tab:blue")
    if any(v is not None for v in val):
        plt.plot(steps, val, "-s", ms=3, label="val CE", color="tab:orange")
    plt.xlabel("training step")
    plt.ylabel("mean token cross-entropy")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_cross_domain(path, table: dict, expert_names=("prose", "code")) -> None:
    """``table[data_kind] = {expert_name: nelbo}``."""
    kinds = list(table.keys())
    x = np.arange(len(kinds))
    w = 0.8 / max(len(expert_names), 1)
    plt.figure(figsize=(7.5, 4.2))
    for j, en in enumerate(expert_names):
        vals = [table[k][en] for k in kinds]
        plt.bar(x + (j - (len(expert_names) - 1) / 2) * w, vals, w, label=f"scored by {en}")
    plt.xticks(x, kinds)
    plt.ylabel("per-sequence NELBO (lower = better)")
    plt.title("Specialization gate (cross-domain scores)")
    plt.legend()
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_lambda_trace(path, lam_fields: dict, title: str = "Per-position prose weight") -> None:
    """``lam_fields[name] = [L, 2]`` array; plots weight on expert 0 (prose)."""
    plt.figure(figsize=(10, 4.2))
    for name, lam in lam_fields.items():
        lam = np.asarray(lam)
        plt.plot(np.arange(lam.shape[0]), lam[:, 0], "-", lw=1.6, label=name, alpha=0.85)
    plt.xlabel("position l")
    plt.ylabel("lambda_prose (weight on prose expert)")
    plt.ylim(-0.05, 1.05)
    plt.title(title)
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_reconstruction_bars(path, acc: dict, ylabel="editable-token accuracy") -> None:
    names = list(acc.keys())
    vals = [acc[n] for n in names]
    plt.figure(figsize=(max(8, 1.2 * len(names)), 4.5))
    bars = plt.bar(range(len(names)), vals, color="steelblue")
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=8)
    plt.xticks(range(len(names)), names, rotation=20, ha="right", fontsize=8)
    plt.ylabel(ylabel)
    plt.ylim(0, min(1.0, (max(vals) if vals else 1.0) + 0.1))
    plt.title("Reconstruction accuracy by method")
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_nelbo_gap(path, hist: list[dict]) -> None:
    """Recovery trace: mean |gap| and mean prose weight vs. iteration."""
    its = [h["iter"] for h in hist]
    gap = [h["mean_abs_gap"] for h in hist]
    lp = [h["lambda_prose_mean"] for h in hist]
    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    ax1.plot(its, gap, "-o", ms=3, color="tab:red", label="mean |NELBO gap|")
    ax1.set_xlabel("recovery iteration")
    ax1.set_ylabel("mean |NELBO gap|", color="tab:red")
    ax1.tick_params(axis="y", labelcolor="tab:red")
    ax2 = ax1.twinx()
    ax2.plot(its, lp, "-s", ms=3, color="tab:blue", label="mean lambda_prose")
    ax2.set_ylabel("mean lambda_prose", color="tab:blue")
    ax2.set_ylim(-0.05, 1.05)
    ax2.tick_params(axis="y", labelcolor="tab:blue")
    plt.title("Evidence-gradient recovery trace")
    fig.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_token_heatmap(path, lam: np.ndarray, region_labels=None,
                       chars: str | None = None, title="Recovered prose weight") -> None:
    """1-row heatmap of lambda_prose along positions, with optional region band."""
    lam = np.asarray(lam)
    a = lam[:, 0][None, :]
    nrows = 2 if region_labels is not None else 1
    fig, axes = plt.subplots(nrows, 1, figsize=(11, 1.6 + 0.6 * nrows),
                             squeeze=False, gridspec_kw={"hspace": 0.5})
    im = axes[0, 0].imshow(a, aspect="auto", cmap="coolwarm_r", vmin=0, vmax=1)
    axes[0, 0].set_yticks([0])
    axes[0, 0].set_yticklabels(["lambda_prose"])
    axes[0, 0].set_title(title)
    fig.colorbar(im, ax=axes[0, 0], fraction=0.025, pad=0.01)
    if region_labels is not None:
        codes = np.array([0 if r == "prose" else 1 for r in region_labels])[None, :]
        axes[1, 0].imshow(codes, aspect="auto", cmap="coolwarm_r", vmin=0, vmax=1)
        axes[1, 0].set_yticks([0])
        axes[1, 0].set_yticklabels(["true region"])
        axes[1, 0].set_xlabel("position l  (blue=prose, red=code)")
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
