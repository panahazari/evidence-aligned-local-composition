"""Constant and derived composition fields used as baselines.

A field is an ``[L, E]`` array of simplex rows, one weight vector per position.
The recovered local field is compared against fields that do not vary with
position, plus two controls:

* ``equal_field``           uniform weights, the no-information reference
* ``vertex_field``          a single expert everywhere
* ``oracle_field``          one-hot routing from true region labels (privileged)
* ``hard_threshold_field``  a recovered field collapsed to its per-position argmax
* ``shuffle_position_field`` a recovered field with positions permuted, which
  keeps the marginal weights and destroys only their placement

The last one is the control that separates "the weights are right on average"
from "the weights are in the right places".
"""

from __future__ import annotations

import numpy as np


def vertex_field(L: int, E: int, i: int) -> np.ndarray:
    lam = np.zeros((L, E))
    lam[:, i] = 1.0
    return lam


def equal_field(L: int, E: int) -> np.ndarray:
    return np.full((L, E), 1.0 / E)


def oracle_field(region_labels: list[str], labels: tuple[str, ...]) -> np.ndarray:
    """One-hot routing from exact region labels."""
    E = len(labels)
    idx = {lab: i for i, lab in enumerate(labels)}
    lam = np.zeros((len(region_labels), E))
    for l, lab in enumerate(region_labels):
        lam[l, idx.get(lab, 0)] = 1.0
    return lam


def hard_threshold_field(lam: np.ndarray) -> np.ndarray:
    out = np.zeros_like(lam)
    out[np.arange(lam.shape[0]), lam.argmax(axis=1)] = 1.0
    return out


def shuffle_position_field(lam: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    perm = rng.permutation(lam.shape[0])
    return lam[perm]
