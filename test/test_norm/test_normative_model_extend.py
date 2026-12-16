import re
import warnings

import pytest

from pcntoolkit.dataio.norm_data import NormData
from pcntoolkit.normative_model import NormativeModel
from pcntoolkit.util.output import Output, Warnings
from test.fixtures.blr_model_fixtures import *
from test.fixtures.data_fixtures import *
from test.fixtures.norm_data_fixtures import *


@pytest.fixture(scope="module")
def extend_norm_data_1be(
    n_test_subjects: int,
    n_covariates: int,
    n_response_vars: int,
    batch_effect_values: list[list[int]],
) -> NormData:
    """Build extension data with one fewer batch effect than the model."""
    X, y, batch_effects = np_arrays(
        n_test_subjects,
        n_covariates,
        n_response_vars,
        batch_effect_values[:1],
    )
    return NormData.from_ndarrays("extend_1be", X, y, batch_effects)


def test_extend_should_fit_with_matching_batch_effects(
    fitted_norm_blr_model: NormativeModel,
    norm_data_from_arrays: NormData,
) -> None:
    """Extension succeeds when all model batch effects are present."""
    extended = fitted_norm_blr_model.extend(norm_data_from_arrays)

    assert extended.is_fitted


def test_extend_should_warn_when_batch_effect_is_missing(
    fitted_norm_blr_model: NormativeModel,
    extend_norm_data_1be: NormData,
) -> None:
    """Extension warns and names batch effects omitted from the input data."""
    Output.set_show_warnings(True)

    with pytest.warns(
        UserWarning,
        match=re.escape(Warnings.EXTEND_DATA_FEWER_BATCH_EFFECTS),
    ) as caught:
        fitted_norm_blr_model.extend(extend_norm_data_1be)

    assert "batch_effect_1" in str(caught[0].message)


def test_extend_should_not_warn_when_batch_effects_match(
    fitted_norm_blr_model: NormativeModel,
    norm_data_from_arrays: NormData,
) -> None:
    """Extension does not warn when the batch-effect dimensions match."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted_norm_blr_model.extend(norm_data_from_arrays)

    assert not any(
        Warnings.EXTEND_DATA_FEWER_BATCH_EFFECTS in str(warning.message)
        for warning in caught
    )
