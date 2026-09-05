"""Shared byte-level tokenizer for both experts.

We reuse :class:`dfm_text.tokenizer.ByteTokenizer` so that the prose and code
experts share an identical, fixed vocabulary (256 byte values + one ``[MASK]``
token, ``vocab_size = 257``, ``mask_id = 256``). Byte tokenization needs no
vocabulary fitting, so both experts trivially agree on the token space, which is
a hard requirement for composing their logits position-by-position.
"""

from __future__ import annotations

from . import runs as run_utils

run_utils.add_dfm_to_path()

from .dfm_text.tokenizer import (  # noqa: E402  (path injected above)
    ByteTokenizer,
    CharTokenizer,
    build_tokenizer,
    load_tokenizer,
)

__all__ = [
    "ByteTokenizer",
    "CharTokenizer",
    "build_tokenizer",
    "load_tokenizer",
    "get_tokenizer",
]


def get_tokenizer(kind: str = "byte"):
    """Return a fresh tokenizer. ``byte`` is the default and recommended mode.

    The ``char`` mode would need fitted text and would NOT guarantee a shared
    vocab between experts, so it is intentionally not used in this experiment.
    """
    if kind != "byte":
        raise ValueError(
            "byte-level composition requires the byte tokenizer for a shared expert vocab; "
            f"got kind={kind!r}"
        )
    return ByteTokenizer()
