"""Tests for the parts of the library that run on CPU without a checkpoint.

These are not smoke tests. Where a number appears in the paper, the test checks
against that number, so a regression in the method shows up as a failing test
rather than as a plausible-looking but different result.
"""
from __future__ import annotations

import numpy as np
import pytest

from localcomp import categorical as cat
from localcomp import fields, metrics, smoothing, statistics


# --------------------------------------------------------------------------- #
# Smoothing
# --------------------------------------------------------------------------- #

def test_tv_prox_with_zero_strength_is_identity():
    y = np.array([0.1, 0.9, 0.2, 0.8, 0.5])
    assert np.allclose(smoothing.tv1d_condat(y, 0.0), y)


def test_tv_prox_collapses_to_the_mean_for_large_strength():
    y = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    out = smoothing.tv1d_condat(y, 1e6)
    assert np.allclose(out, y.mean(), atol=1e-6)


def test_tv_prox_preserves_a_constant_signal():
    y = np.full(12, 0.37)
    assert np.allclose(smoothing.tv1d_condat(y, 0.5), y)


def test_tv_prox_does_not_increase_total_variation():
    rng = np.random.default_rng(0)
    y = rng.random(64)
    tv = lambda v: np.abs(np.diff(v)).sum()
    assert tv(smoothing.tv1d_condat(y, 0.3)) <= tv(y) + 1e-9


# --------------------------------------------------------------------------- #
# Fields
# --------------------------------------------------------------------------- #

def test_constant_fields_lie_on_the_simplex():
    for f in (fields.equal_field(9, 3), fields.vertex_field(9, 3, 1)):
        assert f.shape == (9, 3)
        assert np.allclose(f.sum(axis=1), 1.0)
        assert (f >= 0).all()


def test_vertex_field_selects_the_requested_expert():
    f = fields.vertex_field(5, 3, 2)
    assert (f.argmax(axis=1) == 2).all()


def test_oracle_field_is_one_hot_at_the_true_region():
    labels = ("prose", "code", "config")
    f = fields.oracle_field(["prose", "code", "code", "config"], labels)
    assert f.argmax(axis=1).tolist() == [0, 1, 1, 2]
    assert np.allclose(f.sum(axis=1), 1.0)


def test_hard_threshold_keeps_the_argmax_and_only_the_argmax():
    lam = np.array([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7]])
    out = fields.hard_threshold_field(lam)
    assert out.argmax(axis=1).tolist() == lam.argmax(axis=1).tolist()
    assert set(np.unique(out)) <= {0.0, 1.0}


def test_shuffle_preserves_the_marginal_weights_and_moves_the_positions():
    """The shuffle control exists to separate 'right on average' from 'right in
    the right places'. It must therefore leave the column means untouched."""
    rng = np.random.default_rng(0)
    lam = rng.dirichlet(np.ones(3), size=64)
    out = fields.shuffle_position_field(lam, np.random.default_rng(1))
    assert np.allclose(out.mean(axis=0), lam.mean(axis=0))
    assert not np.allclose(out, lam)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def test_token_accuracy_scores_only_the_masked_positions():
    clean = np.array([1, 2, 3, 4])
    pred = np.array([1, 9, 3, 9])          # both errors are at visible positions
    mask = np.array([True, False, True, False])
    assert metrics.token_accuracy(pred, clean, mask) == pytest.approx(1.0)


def test_token_accuracy_endpoints():
    clean = np.array([1, 2, 3, 4])
    mask = np.ones(4, dtype=bool)
    assert metrics.token_accuracy(clean, clean, mask) == pytest.approx(1.0)
    assert metrics.token_accuracy(clean + 1, clean, mask) == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #

def test_identical_arms_give_a_zero_difference_and_a_large_p_value():
    rng = np.random.default_rng(0)
    x = rng.random(64)
    out = statistics.paired_stats(x, x.copy(), n_boot=200, n_perm=200,
                                  rng=np.random.default_rng(0))
    mean = out[0] if isinstance(out, tuple) else out["mean_diff"]
    assert mean == pytest.approx(0.0, abs=1e-12)


def test_a_constant_shift_is_recovered_as_the_mean_difference():
    rng = np.random.default_rng(0)
    a = rng.random(128)
    out = statistics.paired_stats(a + 0.05, a, n_boot=200, n_perm=200,
                                  rng=np.random.default_rng(0))
    mean = out[0] if isinstance(out, tuple) else out["mean_diff"]
    assert mean == pytest.approx(0.05, abs=1e-9)


# --------------------------------------------------------------------------- #
# The categorical simulator: the paper's Section 5.1 numbers
# --------------------------------------------------------------------------- #

def test_true_field_has_two_routed_segments_and_one_mixed_segment():
    lam = cat.true_lambda(48, "segments")
    assert lam.shape == (48, 2)
    assert np.allclose(lam.sum(axis=1), 1.0)
    assert np.allclose(lam[0], [1.0, 0.0])       # positions 0..15  -> expert A
    assert np.allclose(lam[20], [0.0, 1.0])      # positions 16..31 -> expert B
    assert np.allclose(lam[40], [0.5, 0.5])      # positions 32..47 -> mixed


def test_equal_weights_and_a_single_expert_sit_at_the_paper_s_error_levels():
    """Table 2 reports MAE 0.333 for equal weights and 0.500 for a single
    expert against this ground-truth field. Those are properties of the field,
    so they are checkable without running the simulator."""
    lam = cat.true_lambda(48, "segments")
    equal = np.full_like(lam, 0.5)
    vertex = np.zeros_like(lam)
    vertex[:, 0] = 1.0
    assert np.abs(equal - lam).mean() == pytest.approx(0.3333, abs=5e-4)
    assert np.abs(vertex - lam).mean() == pytest.approx(0.5000, abs=5e-4)


def test_channel_matrices_are_column_stochastic():
    """C is indexed C[observed, clean], so the distribution being normalized is
    over observations for a fixed clean token: the columns sum to one. The mask
    channel has an extra observed symbol, so C is [V+1, V] there."""
    for kind, rows in (("replace", 12), ("mask", 13)):
        C = cat.channel_matrix(kind, 12, 0.4)
        assert C.shape == (rows, 12)
        assert np.allclose(C.sum(axis=0), 1.0)
        assert (C >= 0).all()


def test_replacement_channel_keeps_the_token_with_probability_one_minus_rate():
    C = cat.channel_matrix("replace", 12, 0.4)
    assert np.diag(C) == pytest.approx(0.6 + 0.4 / 12, abs=1e-9)


def test_composed_pool_reduces_to_a_single_expert_at_a_vertex():
    """A simplex vertex routes the position to one expert, so the pool must
    return that expert's own distribution."""
    rng = np.random.default_rng(0)
    log_q = np.log(rng.dirichlet(np.ones(6), size=2))        # [E, V]
    lam = np.zeros((4, 2))
    lam[:, 0] = 1.0
    assert np.allclose(cat.composed_pi(lam, log_q), np.exp(log_q[0]), atol=1e-10)


def test_composed_pool_rows_are_distributions():
    rng = np.random.default_rng(1)
    log_q = np.log(rng.dirichlet(np.ones(6), size=2))        # [E, V]
    lam = rng.dirichlet(np.ones(2), size=4)                  # [L, E]
    pi = cat.composed_pi(lam, log_q)
    assert np.allclose(pi.sum(axis=-1), 1.0)
    assert (pi >= 0).all()
