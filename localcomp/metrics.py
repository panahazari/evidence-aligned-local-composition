"""Evaluation metrics.

Masked-token accuracy is exact-match restoration at the corrupted positions
only. Visible positions are copied unchanged by every method, so including them
would dilute the comparison with tokens no method had to predict.

Field accuracy is the fraction of positions whose highest-weight expert matches
the region label. Region labels are used for evaluation only, never during
inference.
"""

from __future__ import annotations

import numpy as np


def token_accuracy(pred, clean, mask=None) -> float:
    pred, clean = np.asarray(pred), np.asarray(clean)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.sum() == 0:
            return float("nan")
        return float((pred[mask] == clean[mask]).mean())
    return float((pred == clean).mean())


def region_accuracies(pred, clean, edit_mask, region_labels,
                      labels: tuple[str, ...]) -> dict:
    """Masked-token accuracy restricted to each regime's positions."""
    pred, clean = np.asarray(pred), np.asarray(clean)
    edit = np.asarray(edit_mask, dtype=bool)
    regs = np.asarray(region_labels)
    out = {}
    for lab in labels:
        m = edit & (regs == lab)
        out[f"{lab}_region_acc"] = token_accuracy(pred, clean, m)
    return out
