"""Evidence-aligned local composition of discrete experts.

Restores a corrupted discrete sequence using several frozen domain experts, by
inferring a simplex-valued weight at every position from the marginal evidence
of the observation under a known corruption channel. No region labels and no
trained router.

The pieces, in the order the method uses them:

    channels     the corruption model p_c(y|x) and its per-token likelihood
    composition  the composed prior: a log-linear pool of expert logits
    energies     per-position expert energies from denoising losses
    evidence     the posterior-minus-prior update that recovers the field
    smoothing    the total-variation prox / moving-average blend over positions
    decoding     filling masked tokens from the composed logits

and for evaluation:

    baselines    independently optimized global weight, best single expert
    fields       constant and derived reference fields, plus shuffle controls
    metrics      masked-token accuracy and field accuracy
    statistics   document-clustered paired bootstrap and permutation tests

``categorical`` is the exact simulator used for controlled validation, where the
composed prior, its posterior and the evidence gradient are all computable in
closed form.

Most of the library is framework-light. Only ``composition``, ``energies``,
``decoding`` and ``experts.pretrained`` require torch and a discrete
flow-matching checkpoint; ``categorical``, ``smoothing``, ``fields``,
``metrics`` and ``statistics`` are numpy only and run on CPU.
"""

__version__ = "1.0.0"

__all__ = [
    "categorical",
    "fields",
    "metrics",
    "smoothing",
    "statistics",
]
