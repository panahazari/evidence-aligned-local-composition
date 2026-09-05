#
# Weighted composition of FS-DFM experts for decorruption.
#
# WHERE COMPOSITION HAPPENS (and why it is valid):
# Each FS-DFM expert returns, at every denoising time t, a *factorized
# categorical posterior* p^{(i)}_{1|t}(x_1 | x_t) over the vocab (one categorical
# per position). The product-of-experts target
#       p_lambda(x|y) ∝ p_c(y|x)^rho · q_sport(x)^{l_s} · q_art(x)^{l_a}
# factorizes per position into a product of categoricals, and a product of
# categoricals is exactly a softmax of the *weighted sum of logits*:
#       ell_lambda = l_s · ell_sport + l_a · ell_art + rho · ell_obs.
# So the correct place to combine is the per-step posterior logits, BEFORE the
# softmax and before converting to the CTMC jump-rate generator. We then reuse
# the repo's unmodified solver (finite_probs_to_generator -> Poisson _step).
#
# OBSERVATION TERM ell_obs:
#   * Known (uncorrupted) positions are *clamped* to the observation y via the
#     solver's edit_mask -> this is the hard p_c(y|x) for mask/delete/span.
#   * For 'replace'/blind corruption, where the observed token at an editable
#     position carries (possibly misleading) information, we additionally add a
#     soft logit bias rho toward the observed token at editable positions.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn.functional as F

from flow_matching.solver.discrete_solver_fsdfm import (
    MixtureDiscreteEulerSolver,
    get_solver_by_name,
)
from .experts.pretrained import LogitsModel


class ComposedProbs(torch.nn.Module):
    """Implements the WrappedModel contract: forward(x, t, **extras) -> probs.

    probs = softmax( sum_i w_i * logits_i(x,t)  +  rho * obs_bias ).

    `obs_bias` is a [B, L, V] tensor (or None) added only where it is meaningful
    (editable positions for replace/blind). It is set per-decorruption via
    `set_observation`. A forward counter exposes the per-call NFE accounting.
    """

    def __init__(self, experts: List[LogitsModel], dt_conditioned: bool = False):
        super().__init__()
        self.experts = torch.nn.ModuleList(experts)
        self.dt_conditioned = dt_conditioned
        self.register_buffer("weights", torch.ones(len(experts)) / len(experts), persistent=False)
        self.rho: float = 0.0
        self._obs_bias: Optional[torch.Tensor] = None  # [B, L, V] or None
        self.n_forward = 0       # number of composed forward calls
        self.n_expert_evals = 0  # total expert network evaluations

    def set_weights(self, weights):
        """Composition weights. Either a per-expert vector `[E]` (global lambda)
        or a per-position tensor `[L, E]` / `[B, L, E]` (e.g. oracle routing,
        where each position uses a different mix of experts)."""
        w = torch.as_tensor(weights, dtype=torch.float32, device=self.weights.device)
        assert w.shape[-1] == len(self.experts), \
            f"last dim {w.shape[-1]} must equal n_experts {len(self.experts)}"
        self.weights = w

    def set_observation(self, obs_bias: Optional[torch.Tensor], rho: float):
        self._obs_bias = obs_bias
        self.rho = float(rho)

    def reset_counters(self):
        self.n_forward = 0
        self.n_expert_evals = 0

    def forward(self, x, t, **extras):
        self.n_forward += 1
        logits = None
        for i, expert in enumerate(self.experts):
            li = expert(x, t, **extras)  # [B, L, V] raw logits
            self.n_expert_evals += 1
            wi = self.weights[..., i]                       # scalar | [L] | [B, L]
            wi = wi if wi.dim() == 0 else wi.unsqueeze(-1)  # -> broadcast over V
            logits = li * wi if logits is None else logits + li * wi
        if self._obs_bias is not None and self.rho != 0.0:
            logits = logits + self.rho * self._obs_bias
        return torch.softmax(logits, dim=-1)


@dataclass
class SampleResult:
    samples: torch.Tensor          # [B, L] decorrupted token ids
    nfe: int                       # composed forward evaluations (solver steps)
    expert_evals: int              # total expert network evaluations
    steps: int


def build_obs_bias(observed_ids, edit_mask, vocab_size, use_observed_at_edit):
    """One-hot logit bias toward observed tokens at editable positions.

    Returns None when the observation carries no token info at editable
    positions (pure masking / span), in which case consistency is enforced only
    by clamping the known positions.
    """
    if not use_observed_at_edit:
        return None
    B, L = observed_ids.shape
    bias = torch.zeros(B, L, vocab_size, device=observed_ids.device)
    idx = observed_ids.clamp(0, vocab_size - 1).unsqueeze(-1)
    bias.scatter_(-1, idx, 1.0)
    bias = bias * edit_mask.unsqueeze(-1).to(bias.dtype)  # only editable positions
    return bias


@torch.no_grad()
def decorrupt(
    composed: ComposedProbs,
    observed_ids: torch.Tensor,   # [B, L]  the observation y
    edit_mask: torch.Tensor,      # [B, L]  True = editable/unknown
    source_distribution,          # MaskedSourceDistribution | UniformSourceDistribution
    path,
    weights,
    rho: float = 0.0,
    sampling_steps: int = 64,
    vocab_size: int = 50257,
    solver_name: str = "mixture_euler",
    time_epsilon: float = 1e-3,
    use_observed_at_edit: bool = False,
    dtype_categorical: torch.dtype = torch.float64,
    device: str = "cuda",
) -> SampleResult:
    """Generate decorrupted samples x ~ p_lambda(.|y) for one batch.

    Known positions (edit_mask == False) are clamped to observed_ids (hard
    observation consistency). Editable positions start from the source
    distribution and are denoised under the composed posterior.
    """
    observed_ids = observed_ids.to(device)
    edit_mask = edit_mask.to(device).bool()
    composed.set_weights(weights)

    add_token = 1 if source_distribution.masked else 0
    obs_bias = build_obs_bias(
        observed_ids, edit_mask, vocab_size + add_token, use_observed_at_edit
    )
    composed.set_observation(obs_bias, rho)

    mask_token = vocab_size if source_distribution.masked else -1
    solver_cls = get_solver_by_name(solver_name)
    solver = solver_cls(
        model=composed,
        path=path,
        vocabulary_size=vocab_size,   # solver adds +1 internally if mask_token != -1
        mask_token=mask_token,
    )

    # x_init: source sample at editable positions, observed token at known ones.
    x_src = source_distribution.sample(tensor_size=observed_ids.shape, device=device)
    x_init = torch.where(edit_mask, x_src, observed_ids)

    composed.reset_counters()
    samples = solver.sample_masked(
        x_init=x_init,
        step_size=1.0 / sampling_steps,
        edit_mask=edit_mask,
        time_grid=torch.tensor([0.0, 1.0 - time_epsilon]),
        dtype_categorical=dtype_categorical,
        unmask_change=False,
        can_apply_dt=True,
    )
    return SampleResult(
        samples=samples,
        nfe=composed.n_forward,
        expert_evals=composed.n_expert_evals,
        steps=sampling_steps,
    )
