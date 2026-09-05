"""Low-rank adaptation of a frozen base model.

Every expert pair in the paper is fine-tuned from one shared base with an
identical recipe: rank 16, alpha 32, same learning rate, same number of steps.
Sharing the base and the recipe is deliberate. It removes architecture and
schedule as explanations for why two experts differ, which leaves the domain
data as the intended source of specialization, and it is what makes the
specialization margins comparable across pairs.

``merge_and_unwrap_lora`` folds the adapters back into the base weights, so a
composed expert costs no more at inference than the base model.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = rank
        self.scale = alpha / rank
        self.A = nn.Parameter(torch.zeros(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(x, self.A), self.B)

    @torch.no_grad()
    def merge_(self):
        self.base.weight.add_((self.scale * (self.B @ self.A)).to(self.base.weight.dtype))


def inject_lora(model: nn.Module, rank: int, alpha: int) -> int:
    n = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child, rank, alpha))
                n += 1
    return n


def merge_and_unwrap_lora(model: nn.Module):
    """Merge LoRA deltas into the base weights and restore plain nn.Linear
    modules, so model.state_dict() matches a vanilla Transformer (keys like
    `blocks.0.qw.weight`, no `.base`/`.A`/`.B`)."""
    for module in model.modules():
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                child.merge_()
                setattr(module, child_name, child.base)
