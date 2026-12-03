from __future__ import annotations

import numpy as np

from tcc2.statistics import diebold_mariano, holm_adjust


def test_diebold_mariano_equal_losses_are_non_significant():
    losses = np.array([0.2, 0.4, 0.3, 0.5, 0.7, 0.1])
    result = diebold_mariano(losses, losses)
    assert np.isclose(result['statistic'], 0.0)
    assert np.isclose(result['p_value'], 1.0)
    assert result['mean_loss_diff'] == 0.0


def test_diebold_mariano_unequal_variable_losses_return_finite_result():
    loss_a = np.linspace(1.0, 2.0, 30) + np.sin(np.arange(30)) * 0.05
    loss_b = np.linspace(0.7, 1.3, 30) + np.cos(np.arange(30)) * 0.03
    result = diebold_mariano(loss_a, loss_b)
    assert np.isfinite(result['statistic'])
    assert np.isfinite(result['p_value'])
    assert 0.0 <= result['p_value'] <= 1.0
    assert result['mean_loss_diff'] > 0.0


def test_holm_adjust_matches_known_three_test_example_and_is_bounded():
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    assert np.allclose(adjusted, [0.03, 0.06, 0.06])
    assert np.all((adjusted >= 0.0) & (adjusted <= 1.0))


def test_holm_adjust_preserves_monotonicity_in_sorted_order():
    p_values = np.array([0.20, 0.001, 0.03, 0.07])
    adjusted = holm_adjust(p_values)
    order = np.argsort(p_values)
    assert np.all(np.diff(adjusted[order]) >= -1e-12)
