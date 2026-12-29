"""Tests for VelocityModel and ZDiffScore."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pcntoolkit.dataio.norm_data import NormData
from pcntoolkit.longitudinal.correlation_matrix import CorrelationMatrix
from pcntoolkit.longitudinal.velocity_model import VelocityModel
from pcntoolkit.longitudinal.zdiff_score import ZDiffScore
from test.test_longitudinal.conftest import (
    expected_zgain,
    set_z_scores,
)

# ------------------------------------------------------------------ #
# VelocityModel — formula and edge cases
# ------------------------------------------------------------------ #


@pytest.fixture
def zgain_setup(
    fitted_norm_blr_model,
    correlation_matrix_array_factory,
    blr_longitudinal_dataframe_factory,
    blr_predicted_norm_data_factory,
):
    """Return a builder for a VelocityModel scorer and matching predicted NormData."""

    def _build(
        *,
        z_values: np.ndarray,
        ages_subject_a: tuple[float, float] = (20.0, 21.0),
        visits_subject_a: tuple[int, int] = (1, 2),
        r: float = 0.8,
        extra_visits: list[int] | None = None,
    ) -> tuple[VelocityModel, NormData, CorrelationMatrix]:
        df = blr_longitudinal_dataframe_factory(extra_visits=extra_visits)
        if extra_visits is None:
            mask = df["sub_id"] == "a"
            df.loc[mask, "visit"] = list(visits_subject_a)
            df.loc[mask, "covariate_0"] = list(ages_subject_a)
        data = blr_predicted_norm_data_factory(df, z_values=z_values)
        matrix = correlation_matrix_array_factory(
            max_age=25,
            response_vars=["response_var_0"],
            offset_correlations={1: r},
            covariate="covariate_0",
        )
        corr = CorrelationMatrix(
            matrix,
            covariate="covariate_0",
            estimated_range=(0, 25),
        )
        scorer = VelocityModel(fitted_norm_blr_model, corr)
        return scorer, data, corr

    return _build


def test_zgain_formula_with_nonzero_prior_z(zgain_setup):
    z_prev, z_last, r = 1.5, 0.2, 0.8
    scorer, data, _ = zgain_setup(
        z_values=np.array([[z_prev], [z_last], [0.0], [0.0]]),
    )
    scores = scorer.score(data)
    expected = expected_zgain(z_prev, z_last, r)
    assert scores.sel(
        subjects="a", response_vars="response_var_0"
    ).item() == pytest.approx(expected)


@pytest.mark.parametrize("r", [0.0, -0.5, 0.95])
def test_zgain_formula_across_correlation_values(zgain_setup, r):
    z_prev, z_last = 0.5, 2.0
    scorer, data, _ = zgain_setup(
        z_values=np.array([[z_prev], [z_last], [0.0], [0.0]]),
        r=r,
    )
    scores = scorer.score(data)
    assert scores.sel(
        subjects="a", response_vars="response_var_0"
    ).item() == pytest.approx(expected_zgain(z_prev, z_last, r))


@pytest.mark.parametrize(
    "history",
    [
        [0.0, 5.0],
        [2.0, 5.0],
        [0.0, 2.0, 5.0],
    ],
)
def test_zgain_uses_all_visits(zgain_setup, history):
    latest, r = 1.0, 0.8
    n_history = len(history)

    scorer, data, corr = zgain_setup(
        z_values=np.array([*history, latest, 0.0, 0.0]).reshape(-1, 1),
        extra_visits=list(range(1, n_history + 2)),
    )

    corr.matrix.values[0, :, :] = r
    np.fill_diagonal(corr.matrix.values[0], 1.0)

    weight = r / (1 + (n_history - 1) * r)

    expected_mean = weight * sum(history)
    expected_variance = 1 - n_history * r * weight

    expected = (latest - expected_mean) / np.sqrt(expected_variance)

    scores = scorer.score(data)

    assert scores.sel(
        subjects="a", response_vars="response_var_0"
    ).item() == pytest.approx(expected)


def test_zgain_uses_distinct_pairwise_correlations(
    fitted_norm_blr_model,
    correlation_matrix_array_factory,
    blr_longitudinal_dataframe_factory,
    blr_predicted_norm_data_factory,
):
    df = blr_longitudinal_dataframe_factory(extra_visits=[1, 2, 3])
    df = df[df["sub_id"] == "a"].copy()

    df["covariate_0"] = df["visit"].map({1: 20.0, 2: 21.0, 3: 22.0})

    # Deliberately reverse the observation row order.
    df = df.sort_values("visit", ascending=False).reset_index(drop=True)

    z_values = df["visit"].map({1: 1.0, 2: 2.0, 3: 3.0}).to_numpy().reshape(-1, 1)

    data = blr_predicted_norm_data_factory(
        df,
        z_values=z_values,
    )

    matrix = correlation_matrix_array_factory(
        max_age=25,
        response_vars=["response_var_0"],
        covariate="covariate_0",
    )

    for a, b, r in [
        (20, 21, 0.5),
        (20, 22, 0.6),
        (21, 22, 0.2),
    ]:
        matrix.values[0, a, b] = r
        matrix.values[0, b, a] = r

    corr = CorrelationMatrix(
        matrix,
        covariate="covariate_0",
        estimated_range=(0, 25),
    )

    scores = VelocityModel(fitted_norm_blr_model, corr).score(data)

    expected_mean = 2 / 5
    expected_variance = 47 / 75
    expected = (3.0 - expected_mean) / np.sqrt(expected_variance)

    assert scores.sel(
        subjects="a",
        response_vars="response_var_0",
    ).item() == pytest.approx(expected)

    @pytest.mark.parametrize(
        "z_values, expected",
        [
            ([np.nan, 2.0, 3.0], expected_zgain(2.0, 3.0, 0.8)),
            ([1.0, np.nan, 3.0], expected_zgain(1.0, 3.0, 0.8)),
            ([1.0, 2.0, np.nan], np.nan),
            ([np.nan, np.nan, 3.0], np.nan),
        ],
    )
    def test_zgain_handles_missing_observations(zgain_setup, z_values, expected):
        scorer, data, corr = zgain_setup(
            z_values=np.array([*z_values, 0.0, 0.0]).reshape(-1, 1),
            extra_visits=[1, 2, 3],
        )

        corr.matrix.values[0, :, :] = 0.8
        np.fill_diagonal(corr.matrix.values[0], 1.0)

        actual = (
            scorer.score(data)
            .sel(
                subjects="a",
                response_vars="response_var_0",
            )
            .item()
        )

        if np.isnan(expected):
            assert np.isnan(actual)
        else:
            assert actual == pytest.approx(expected)


def test_zgain_invalid_joint_correlation_returns_nan(zgain_setup):
    scorer, data, corr = zgain_setup(
        z_values=np.array([[0.0], [5.0], [1.0], [0.0], [0.0]]),
        extra_visits=[1, 2, 3],
    )

    matrix = corr.matrix.values[0]
    matrix[:] = 0.8
    np.fill_diagonal(matrix, 1.0)

    subject_ages = np.asarray(data.get_observation_column(corr.covariate))[
        data.get_subject_ids() == "a"
    ]

    first, _, last = sorted(np.rint(subject_ages).astype(int))

    matrix[first, last] = 0.0
    matrix[last, first] = 0.0

    with pytest.warns(UserWarning, match="Invalid joint correlation matrix"):
        scores = scorer.score(data)

    assert np.isnan(scores.sel(subjects="a", response_vars="response_var_0").item())


@pytest.mark.parametrize(
    "z_values, expected",
    [
        ([np.nan, 2.0, 3.0], expected_zgain(2.0, 3.0, 0.8)),
        ([1.0, np.nan, 3.0], expected_zgain(1.0, 3.0, 0.8)),
        ([1.0, 2.0, np.nan], np.nan),
        ([np.nan, np.nan, 3.0], np.nan),
    ],
)
def test_zgain_handles_missing_observations(zgain_setup, z_values, expected):
    scorer, data, corr = zgain_setup(
        z_values=np.array([*z_values, 0.0, 0.0]).reshape(-1, 1),
        extra_visits=[1, 2, 3],
    )

    corr.matrix.values[0, :, :] = 0.8
    np.fill_diagonal(corr.matrix.values[0], 1.0)

    actual = (
        scorer.score(data)
        .sel(
            subjects="a",
            response_vars="response_var_0",
        )
        .item()
    )

    if np.isnan(expected):
        assert np.isnan(actual)
    else:
        assert actual == pytest.approx(expected)


def test_zgain_isolates_subjects_and_response_variables(
    fitted_norm_blr_model,
    correlation_matrix_array_factory,
):
    df = pd.DataFrame(
        {
            "sub_id": ["a", "a", "a", "b", "b", "c"],
            "visit": [1, 2, 3, 1, 2, 1],
            "covariate_0": [20, 21, 22, 23, 24, 25],
            "covariate_1": [0.0] * 6,
            "batch_effect_0": ["s1"] * 6,
            "batch_effect_1": ["F"] * 6,
            "response_var_0": [1.0] * 6,
            "response_var_1": [1.0] * 6,
        }
    )

    data = NormData.from_dataframe(
        "multiple_responses",
        df,
        covariates=["covariate_0", "covariate_1"],
        batch_effects=["batch_effect_0", "batch_effect_1"],
        response_vars=["response_var_0", "response_var_1"],
        subject_ids="sub_id",
        visits="visit",
    )

    data = set_z_scores(
        data,
        np.array(
            [
                [1.0, 0.5],
                [2.0, -1.0],
                [3.0, 0.5],
                [-1.0, 2.0],
                [0.5, -2.0],
                [1.0, 1.0],
            ]
        ),
    )

    matrix = correlation_matrix_array_factory(
        max_age=25,
        response_vars=["response_var_0", "response_var_1"],
        covariate="covariate_0",
    )

    matrix.values[:] = 0.0

    for region in matrix.values:
        np.fill_diagonal(region, 1.0)

    for rv, a, b, r in [
        (0, 20, 21, 0.5),
        (0, 20, 22, 0.5),
        (0, 21, 22, 0.5),
        (1, 20, 21, 0.8),
        (1, 21, 22, 0.8),
        (0, 23, 24, 0.4),
        (1, 23, 24, -0.3),
    ]:
        matrix.values[rv, a, b] = r
        matrix.values[rv, b, a] = r

    corr = CorrelationMatrix(
        matrix,
        covariate="covariate_0",
        estimated_range=(0, 25),
    )

    scorer = VelocityModel(fitted_norm_blr_model, corr)

    with pytest.warns(
        UserWarning,
        match="Invalid joint correlation matrix",
    ):
        scores = scorer.score(data)

    assert scores.dims == ("subjects", "response_vars")
    assert scores.shape == (3, 2)

    assert scores.sel(
        subjects="a", response_vars="response_var_0"
    ).item() == pytest.approx(2.0 / np.sqrt(2.0 / 3.0))

    assert np.isnan(scores.sel(subjects="a", response_vars="response_var_1").item())

    assert scores.sel(
        subjects="b", response_vars="response_var_0"
    ).item() == pytest.approx(expected_zgain(-1.0, 0.5, 0.4))

    assert scores.sel(
        subjects="b", response_vars="response_var_1"
    ).item() == pytest.approx(expected_zgain(2.0, -2.0, -0.3))

    assert np.isnan(scores.sel(subjects="c").values).all()


def test_zgain_handles_visits_with_same_rounded_age(zgain_setup):
    scorer, data, corr = zgain_setup(
        z_values=np.array([[1.0], [2.0], [0.0], [0.0]]),
        ages_subject_a=(20.1, 20.4),
    )

    scores = scorer.score(data)

    expected = expected_zgain(
        1.0,
        2.0,
        corr.max_correlation,
    )

    assert scores.sel(
        subjects="a",
        response_vars="response_var_0",
    ).item() == pytest.approx(expected)

@pytest.mark.parametrize(
    "missing_indices, expected",
    [
        ([0], expected_zgain(2.0, 3.0, 0.8)),
        ([1], expected_zgain(1.0, 3.0, 0.8)),
        ([2], np.nan),
        ([0, 1], np.nan),
    ],
)
def test_zgain_handles_missing_covariates(
    zgain_setup, missing_indices, expected
):
    scorer, data, corr = zgain_setup(
        z_values=np.array([[1.0], [2.0], [3.0], [0.0], [0.0]]),
        extra_visits=[1, 2, 3],
    )

    corr.matrix.values[0, :, :] = 0.8
    np.fill_diagonal(corr.matrix.values[0], 1.0)

    for index in missing_indices:
        data["X"].loc[
            {
                "observations": data.observations.values[index],
                "covariates": corr.covariate,
            }
        ] = np.nan

    actual = scorer.score(data).sel(
        subjects="a",
        response_vars="response_var_0",
    ).item()

    if np.isnan(expected):
        assert np.isnan(actual)
    else:
        assert actual == pytest.approx(expected)
def test_zgain_sorts_by_visit_label_not_row_order(
    fitted_norm_blr_model,
    correlation_matrix_array_factory,
    blr_longitudinal_dataframe_factory,
    blr_predicted_norm_data_factory,
):
    """Rows shuffled so visit 2 appears before visit 1."""
    df = blr_longitudinal_dataframe_factory(n_subjects=1, ages=(20.0, 21.0))
    df = df.sort_values("visit", ascending=False).reset_index(drop=True)
    z_prev, z_last, r = 1.0, 3.0, 0.8
    data = blr_predicted_norm_data_factory(
        df,
        z_values=np.array([[z_last], [z_prev]]),
    )
    matrix = correlation_matrix_array_factory(
        max_age=25,
        response_vars=["response_var_0"],
        offset_correlations={1: r},
        covariate="covariate_0",
    )
    corr = CorrelationMatrix(matrix, covariate="covariate_0", estimated_range=(0, 25))
    scores = VelocityModel(fitted_norm_blr_model, corr).score(data)
    assert scores.sel(
        subjects="a", response_vars="response_var_0"
    ).item() == pytest.approx(expected_zgain(z_prev, z_last, r))


def test_zgain_leaves_single_visit_subject_as_nan(
    fitted_norm_blr_model,
    correlation_matrix_array_factory,
    blr_longitudinal_dataframe_factory,
    blr_predicted_norm_data_factory,
):
    df = blr_longitudinal_dataframe_factory(n_subjects=2)
    single = df[df["sub_id"] == "b"].iloc[[0]]
    mixed = pd.concat([df[df["sub_id"] == "a"], single], ignore_index=True)

    data = blr_predicted_norm_data_factory(
        mixed,
        z_values=np.array([[0.0], [1.0], [2.0]]),
    )
    matrix = correlation_matrix_array_factory(
        max_age=25,
        response_vars=["response_var_0"],
        covariate="covariate_0",
    )
    corr = CorrelationMatrix(matrix, covariate="covariate_0", estimated_range=(0, 25))
    scores = VelocityModel(fitted_norm_blr_model, corr).score(data)
    assert np.isnan(scores.sel(subjects="b", response_vars="response_var_0").item())
    assert np.isfinite(scores.sel(subjects="a", response_vars="response_var_0").item())


def test_zgain_caches_and_overwrites_on_rescore(
    fitted_norm_blr_model,
    blr_correlation_matrix,
    blr_longitudinal_dataframe_factory,
    blr_predicted_norm_data_factory,
):
    scorer = VelocityModel(fitted_norm_blr_model, blr_correlation_matrix)
    data_v1 = blr_predicted_norm_data_factory(
        blr_longitudinal_dataframe_factory(),
        z_values=np.array([[0.0], [1.0], [0.0], [0.0]]),
    )
    first = scorer.score(data_v1)
    assert scorer.zgain is first

    data_v2 = set_z_scores(data_v1, np.array([[0.0], [5.0], [0.0], [0.0]]))
    second = scorer.score(data_v2)
    assert scorer.zgain is second
    assert second.sel(subjects="a").item() != pytest.approx(
        first.sel(subjects="a").item()
    )


def test_zgain_rejects_unpredicted_data(
    fitted_norm_blr_model,
    blr_correlation_matrix,
    blr_predicted_longitudinal_norm_data,
):
    scorer = VelocityModel(fitted_norm_blr_model, blr_correlation_matrix)
    bad = blr_predicted_longitudinal_norm_data.drop_vars("Z")
    with pytest.raises(ValueError, match="'Z'"):
        scorer.score(bad)


def test_zgain_does_not_need_yhat(
    fitted_norm_blr_model,
    blr_correlation_matrix,
    blr_predicted_longitudinal_norm_data,
):
    scorer = VelocityModel(fitted_norm_blr_model, blr_correlation_matrix)
    data = blr_predicted_longitudinal_norm_data.drop_vars("Yhat")
    scores = scorer.score(data)
    assert scores.sizes["subjects"] == 2


def test_zgain_rejects_duplicate_visit_labels(
    fitted_norm_blr_model,
    blr_correlation_matrix,
    blr_longitudinal_dataframe_factory,
    blr_predicted_norm_data_factory,
):
    scorer = VelocityModel(fitted_norm_blr_model, blr_correlation_matrix)
    data = blr_predicted_norm_data_factory(
        blr_longitudinal_dataframe_factory(duplicate_visits=True)
    )
    with pytest.raises(ValueError, match="identical visit labels"):
        scorer.score(data)


def test_zgain_subject_order_follows_first_appearance(
    fitted_norm_blr_model,
    correlation_matrix_array_factory,
    blr_longitudinal_dataframe_factory,
    blr_predicted_norm_data_factory,
):
    data = blr_predicted_norm_data_factory(
        blr_longitudinal_dataframe_factory(n_subjects=3)
    )
    matrix = correlation_matrix_array_factory(
        response_vars=["response_var_0"],
        covariate="covariate_0",
        max_age=50,
    )
    corr = CorrelationMatrix(matrix, covariate="covariate_0", estimated_range=(0, 50))
    scores = VelocityModel(fitted_norm_blr_model, corr).score(data)
    assert list(scores.coords["subjects"].values) == ["a", "b", "c"]


# ------------------------------------------------------------------ #
# ZDiffScore — formula and edge cases
# ------------------------------------------------------------------ #


def test_zdiff_score_scales_by_reference_spread(
    fitted_norm_blr_model,
    blr_longitudinal_dataframe_factory,
    blr_predicted_norm_data_factory,
):
    ref_df = blr_longitudinal_dataframe_factory(n_subjects=2)
    ref_y = np.array([[10.0], [12.0], [11.0], [13.0]])
    ref_yhat = np.array([[10.0], [10.5], [11.0], [11.5]])
    reference = blr_predicted_norm_data_factory(ref_df, yhat_values=ref_yhat)
    reference["Y"] = (["observations", "response_vars"], ref_y)

    score_df = blr_longitudinal_dataframe_factory(n_subjects=1, ages=(20.0, 21.0))
    y = np.array([[10.0], [12.0]])
    yhat = np.array([[10.0], [10.0]])
    score_data = blr_predicted_norm_data_factory(score_df, yhat_values=yhat)
    score_data["Y"] = (["observations", "response_vars"], y)

    scorer = ZDiffScore(fitted_norm_blr_model, reference)
    scores = scorer.score(score_data)

    ref_deltas = list(
        scorer._compute_residual_change(reference, "response_var_0").values()
    )
    denom = np.sqrt(np.mean(np.square(ref_deltas)))
    target_delta = scorer._compute_residual_change(score_data, "response_var_0")["a"]

    assert scores.sel(
        subjects="a", response_vars="response_var_0"
    ).item() == pytest.approx(target_delta / denom)
    assert scorer.zdiff is scores


def test_zdiff_doubles_when_target_change_doubles(
    fitted_norm_blr_model,
    blr_longitudinal_dataframe_factory,
    blr_predicted_norm_data_factory,
):
    reference = blr_predicted_norm_data_factory(blr_longitudinal_dataframe_factory())
    base_df = blr_longitudinal_dataframe_factory(n_subjects=1, ages=(20.0, 21.0))

    def _score_with_y(y_pair: tuple[float, float]) -> float:
        data = blr_predicted_norm_data_factory(base_df)
        y = np.array([[y_pair[0]], [y_pair[1]]])
        data["Y"] = (["observations", "response_vars"], y)
        scorer = ZDiffScore(fitted_norm_blr_model, reference)
        return float(scorer.score(data).sel(subjects="a").item())

    small = _score_with_y((10.0, 11.0))
    large = _score_with_y((10.0, 12.0))
    assert np.sign(large) == np.sign(small)
    assert abs(large) > abs(small)


def test_zdiff_visit_order_not_row_order(
    fitted_norm_blr_model,
    blr_longitudinal_dataframe_factory,
    blr_predicted_norm_data_factory,
):
    reference = blr_predicted_norm_data_factory(blr_longitudinal_dataframe_factory())
    score_df = blr_longitudinal_dataframe_factory(n_subjects=1)
    score_df = score_df.sort_values("visit", ascending=False).reset_index(drop=True)
    y = np.array([[5.0], [8.0]])
    score_data = blr_predicted_norm_data_factory(score_df, yhat_values=y.copy())

    scorer = ZDiffScore(fitted_norm_blr_model, reference)
    scores = scorer.score(score_data)
    assert np.isfinite(scores.sel(subjects="a").item())


def test_zdiff_zero_reference_variability_raises(
    fitted_norm_blr_model,
    blr_longitudinal_dataframe_factory,
    blr_predicted_norm_data_factory,
):
    df = blr_longitudinal_dataframe_factory()
    flat = blr_predicted_norm_data_factory(df, yhat_values=np.zeros((4, 1)))
    flat["Yhat"] = (["observations", "response_vars"], flat.Y.values.copy())

    scorer = ZDiffScore(fitted_norm_blr_model, flat)
    target = blr_predicted_norm_data_factory(
        blr_longitudinal_dataframe_factory(n_subjects=1)
    )
    with pytest.raises(ValueError, match="zero residual-change variability"):
        scorer.score(target)


def test_zdiff_rejects_non_blr_model(blr_predicted_longitudinal_norm_data):
    class _NotBlrModel:
        template_regression_model = object()

        def check_is_fitted(self) -> None:
            return None

    with pytest.raises(ValueError, match="BLR"):
        ZDiffScore(
            _NotBlrModel(),  # type: ignore[arg-type]
            blr_predicted_longitudinal_norm_data,
        )


def test_zdiff_rejects_more_than_two_visits(
    fitted_norm_blr_model,
    blr_longitudinal_dataframe_factory,
    blr_predicted_norm_data_factory,
):
    reference = blr_predicted_norm_data_factory(blr_longitudinal_dataframe_factory())
    score_data = blr_predicted_norm_data_factory(
        blr_longitudinal_dataframe_factory(n_subjects=1, extra_visits=[1, 2, 3])
    )
    scorer = ZDiffScore(fitted_norm_blr_model, reference)
    with pytest.raises(ValueError, match="at most two visits"):
        scorer.score(score_data)


def test_zdiff_caches_result(
    fitted_norm_blr_model,
    blr_predicted_longitudinal_norm_data,
    blr_longitudinal_dataframe_factory,
    blr_predicted_norm_data_factory,
):
    reference = blr_predicted_longitudinal_norm_data
    target = blr_predicted_norm_data_factory(blr_longitudinal_dataframe_factory())
    scorer = ZDiffScore(fitted_norm_blr_model, reference)
    first = scorer.score(target)
    assert scorer.zdiff is first
    second = scorer.score(target)
    assert scorer.zdiff is second
    assert np.allclose(first.values, second.values)


def test_zdiff_requires_reference_at_init(
    fitted_norm_blr_model,
):
    with pytest.raises(ValueError, match="reference"):
        ZDiffScore(
            fitted_norm_blr_model,
            None,  # type: ignore[arg-type]
        )


# ------------------------------------------------------------------ #
# Saving scores to CSV
# ------------------------------------------------------------------ #


@pytest.mark.parametrize("score_type", ["zgain", "zdiff"])
def test_saved_scores_match_returned_scores(
    score_type,
    tmp_path,
    fitted_norm_blr_model,
    blr_correlation_matrix,
    blr_predicted_longitudinal_norm_data,
    blr_longitudinal_dataframe_factory,
    blr_predicted_norm_data_factory,
):
    if score_type == "zgain":
        scorer = VelocityModel(fitted_norm_blr_model, blr_correlation_matrix)
    else:
        scorer = ZDiffScore(fitted_norm_blr_model, blr_predicted_longitudinal_norm_data)
    data = blr_predicted_norm_data_factory(
        blr_longitudinal_dataframe_factory(),
        z_values=np.array([[0.0], [1.0], [0.5], [-0.3]]),
    )
    save_path = tmp_path / f"{score_type}.csv"

    scores = scorer.score(data, save_path=save_path)

    saved = pd.read_csv(save_path, index_col=0)
    # Compare contents only: ignore column order, index/column names, and the
    # text dtype of subject ids.
    pd.testing.assert_frame_equal(
        saved,
        scores.to_pandas(),
        check_like=True,
        check_names=False,
        check_index_type=False,
    )
