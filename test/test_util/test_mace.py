"""
Tests for the MACE (Mean Absolute Centile Error) metric.

Verifies that MACE is computed per combination of
batch-effect dimensions (Cartesian product), not per
individual batch-effect level.
"""

from unittest.mock import patch

import numpy as np
import xarray as xr

from pcntoolkit.dataio.norm_data import NormData
from pcntoolkit.util.data_utils import iter_batch_combinations
from pcntoolkit.util.evaluator import Evaluator
from test.fixtures.evaluator_fixtures import create_test_data


def generate_centile_data(data: NormData) -> NormData:
    # Select single response variable, as evaluate_mace
    # does internally before calling _evaluate_mace
    data_with_centiles = data.sel({"response_vars": "test_metric"})

    # Generate synthetic centile data
    centile_levels = np.linspace(0.05, 0.95, 19)
    n_obs = len(data_with_centiles.observations)
    y_vals = data_with_centiles["Y"].values.ravel()
    centile_matrix = np.tile(
        np.quantile(y_vals, centile_levels)[:, np.newaxis],
        (1, n_obs),
    )
    data_with_centiles["centiles"] = xr.DataArray(
        centile_matrix,
        dims=("centile", "observations"),
        coords={"centile": centile_levels},
    )

    return data_with_centiles


def test_001_mace_should_averageAllCombos_when_fourBatchDims() -> None:
    """With 4 batch dimensions (2x3x2x2 = 24 combos), MACE should
    average across all combos."""
    n_batch_effects = 4

    # Deterministic dataset with 4 batch dims (24 combos)
    data = create_test_data(n_batch_effects=n_batch_effects)

    # Add synthetic centile curves to the data
    data_with_centiles = generate_centile_data(data)

    # Expected combos from the shared utility.
    # eg ('site1', 'M', 'sc1', 'p1')
    expected_combos = [
        combo
        for combo, _ in iter_batch_combinations(
            data_with_centiles["batch_effects"].values,
            data_with_centiles.unique_batch_effects,
            list(data_with_centiles.batch_effect_dims.values),
        )
    ]

    # Spy on the combinations
    visited: list[tuple[object, ...]] = []

    def recording_iter_batch_combinations(
        batch_values,
        unique_batch_effects,
        batch_dims,
    ):
        """Record every combination produced by the shared helper."""
        combinations = list(
            iter_batch_combinations(
                batch_values,
                unique_batch_effects,
                batch_dims,
            )
        )
        visited.extend(tuple(combination.values()) for combination, _ in combinations)
        return iter(combinations)

    # Run _evaluate_mace
    evaluator = Evaluator()
    with patch(
        "pcntoolkit.util.evaluator.iter_batch_combinations",
        side_effect=recording_iter_batch_combinations,
    ):
        actual = evaluator._evaluate_mace(data_with_centiles)

    # Check that all helper combinations were averaged.
    assert visited == [tuple(combination.values()) for combination in expected_combos]

    # Check MACE value.
    assert 0.0 <= actual <= 1.0


def test_002_mace_should_averageAllSubjects_when_noBatchEffects() -> None:
    """Without batch effects, MACE uses all subjects."""
    # Arrange - deterministic dataset, no batch effects
    data = create_test_data(n_batch_effects=0)

    # Add synthetic centile curves to the data
    data_with_centiles = generate_centile_data(data)

    # Run _evaluate_macet
    evaluator = Evaluator()
    actual = evaluator._evaluate_mace(data_with_centiles)

    # Check MACE value
    assert 0.0 <= actual <= 1.0


def _make_mace_data(
    y: np.ndarray,
    centile_levels: np.ndarray,
    centile_matrix: np.ndarray,
    batch_effects: np.ndarray | None = None,
) -> NormData:
    """Build single-response NormData with explicit Y and centiles."""
    n_obs = len(y)
    attrs: dict[str, list[str]] = {
        "covariates": ["age"],
        "response_vars": ["test_metric"],
    }
    if batch_effects is not None:
        attrs["batch_effect_dims"] = ["site"]

    data = NormData.from_ndarrays(
        name="mace_test",
        X=np.arange(n_obs, dtype=np.float64).reshape(-1, 1),
        Y=y.reshape(-1, 1),
        batch_effects=batch_effects,
        subject_ids=np.arange(n_obs),
        attrs=attrs,
    )
    single = data.sel({"response_vars": "test_metric"})
    single["centiles"] = xr.DataArray(
        centile_matrix,
        dims=("centile", "observations"),
        coords={"centile": centile_levels},
    )
    return single


def test_003_mace_excludes_nan_and_inf_unbatched() -> None:
    """NaN and ±inf entries in Y or centiles are excluded without mutation."""
    levels = np.array([0.1, 0.5, 0.9])
    y = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, np.nan, np.inf, -np.inf])
    centiles = np.array([np.full(11, 0.5), np.full(11, 3.5), np.full(11, 6.5)])
    centiles[1, 0] = np.nan

    data = _make_mace_data(y, levels, centiles)
    y_before = data["Y"].values.copy()
    c_before = data["centiles"].values.copy()

    actual = Evaluator()._evaluate_mace(data)
    # Valid counts: level 0.1 -> 1/8, level 0.5 -> 3/7, level 0.9 -> 7/8
    expected_emp = np.array([1 / 8, 3 / 7, 7 / 8])
    expected = float(np.mean(np.abs(levels - expected_emp)))

    assert np.isclose(actual, expected)
    np.testing.assert_allclose(data["Y"].values, y_before, equal_nan=True)
    np.testing.assert_allclose(data["centiles"].values, c_before, equal_nan=True)


def test_004_mace_skips_all_nan_batch_group() -> None:
    """An all-NaN/inf batch combination yields NaN and is skipped in averaging."""
    levels = np.array([0.1, 0.5, 0.9])
    y = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, np.nan, -np.inf])
    centiles = np.array([np.full(10, 0.5), np.full(10, 3.5), np.full(10, 6.5)])
    batches = np.array([["sA"]] * 8 + [["sB"]] * 2)

    data = _make_mace_data(y, levels, centiles, batch_effects=batches)
    actual = Evaluator()._evaluate_mace(data)
    expected = float(np.mean(np.abs(levels - np.array([1 / 8, 4 / 8, 7 / 8]))))

    assert np.isclose(actual, expected)


def test_005_mace_returns_nan_when_all_entries_invalid() -> None:
    """All-NaN/inf inputs return NaN in both unbatched and batched modes."""
    levels = np.array([0.1, 0.5, 0.9])
    y = np.array([np.nan, np.inf, -np.inf])
    centiles = np.array([np.full(3, 0.5), np.full(3, 3.5), np.full(3, 6.5)])

    unbatched = _make_mace_data(y, levels, centiles)
    assert np.isnan(Evaluator()._evaluate_mace(unbatched))

    batched = _make_mace_data(
        y, levels, centiles, batch_effects=np.array([["sA"], ["sA"], ["sB"]])
    )
    assert np.isnan(Evaluator()._evaluate_mace(batched))
