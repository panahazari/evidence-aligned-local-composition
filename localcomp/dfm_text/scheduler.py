"""Schedulers kappa_t for the DFM probability path.

For the simple two-point path:

    p_t(x^i | x0, x1)
      = (1 - kappa_t) delta_{x0^i}(x^i)
        + kappa_t delta_{x1^i}(x^i).

kappa_t controls the probability that position i has already moved from
source/mask x0^i to data token x1^i.
"""

from __future__ import annotations

import math
import torch


class PolynomialScheduler:
    """kappa_t = t^power.

    power=1 gives the linear scheduler.
    Larger power keeps more tokens masked early and reveals more later.
    """

    def __init__(self, power: float = 1.0, eps: float = 1e-5):
        self.power = float(power)
        self.eps = float(eps)

    def __call__(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = t.clamp(self.eps, 1.0 - self.eps)
        kappa = t.pow(self.power)
        d_kappa = self.power * t.pow(self.power - 1.0)
        return kappa, d_kappa


class CosineScheduler:
    """Smooth scheduler: kappa_t = 1 - cos(pi t / 2).

    This is not required by the theory; it is a convenient smooth choice.
    """

    def __init__(self, eps: float = 1e-5):
        self.eps = float(eps)

    def __call__(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = t.clamp(self.eps, 1.0 - self.eps)
        kappa = 1.0 - torch.cos(0.5 * math.pi * t)
        d_kappa = 0.5 * math.pi * torch.sin(0.5 * math.pi * t)
        return kappa, d_kappa


def make_scheduler(name: str, power: float = 1.0, eps: float = 1e-5):
    if name == "poly":
        return PolynomialScheduler(power=power, eps=eps)
    if name == "cosine":
        return CosineScheduler(eps=eps)
    raise ValueError(f"Unknown scheduler: {name}")
