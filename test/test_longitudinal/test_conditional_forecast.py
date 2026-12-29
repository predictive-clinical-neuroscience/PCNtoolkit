"""Tests for conditional forecasting of longitudinal z-scores."""

import numpy as np
import pytest

from pcntoolkit.math_functions.velocity import conditional_forecast


@pytest.mark.parametrize("n_visits", [2, 3, 5, 10, 25])
def test_conditional_forecast_random_valid_matrices(n_visits):
    rng = np.random.default_rng(619 + n_visits)

    for _ in range(10):
        # Construct a positive-definite covariance matrix.
        a = rng.normal(size=(n_visits, n_visits))
        covariance = a @ a.T + 0.5 * np.eye(n_visits)

        # Convert covariance to a correlation matrix.
        std = np.sqrt(np.diag(covariance))
        correlation = covariance / np.outer(std, std)

        history = rng.normal(size=n_visits - 1)

        actual_mean, actual_variance = conditional_forecast(
            history,
            correlation,
        )

        # Independent reference calculation.
        history_corr = correlation[:-1, :-1]
        latest_corr = correlation[:-1, -1]

        weights = np.linalg.solve(
            history_corr,
            latest_corr,
        )

        expected_mean = weights @ history
        expected_variance = 1.0 - latest_corr @ weights

        assert actual_mean == pytest.approx(expected_mean, rel=1e-10, abs=1e-12)
        assert actual_variance == pytest.approx(expected_variance, rel=1e-10, abs=1e-12)


@pytest.mark.parametrize(
    "r",
    [0.0, 0.99, -0.99, 1.0 - 1e-12, -1.0 + 1e-12],
)
def test_conditional_forecast_boundary_correlations(r):
    history = np.array([1.25])
    correlation = np.array([[1.0, r], [r, 1.0]])

    mean, variance = conditional_forecast(history, correlation)

    assert mean == pytest.approx(r * history[0])
    assert variance == pytest.approx(
        (1.0 - r) * (1.0 + r),
        rel=1e-5,
        abs=1e-15,
    )
    assert variance > 0


@pytest.mark.parametrize(
    "history, correlation, error",
    [
        ([], [[1.0]], ValueError),
        ([[1.0]], np.eye(2), ValueError),
        ([1.0], np.eye(3), ValueError),
        ([np.nan], np.eye(2), ValueError),
        ([np.inf], np.eye(2), ValueError),
        (
            [1.0],
            [[1.0, np.nan], [np.nan, 1.0]],
            ValueError,
        ),
        (
            [1.0],
            [[1.0, 0.2], [0.5, 1.0]],
            ValueError,
        ),
        (
            [1.0],
            [[2.0, 0.5], [0.5, 1.0]],
            ValueError,
        ),
        (
            [1.0],
            [[1.0, 1.0], [1.0, 1.0]],
            np.linalg.LinAlgError,
        ),
    ],
)
def test_conditional_forecast_rejects_invalid_inputs(history, correlation, error):
    with pytest.raises(error):
        conditional_forecast(
            np.asarray(history, dtype=float),
            np.asarray(correlation, dtype=float),
        )
