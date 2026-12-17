"""Tests for downloading pretrained models. They need internet access."""

from pathlib import Path

import pytest

from pcntoolkit import CorrelationMatrix, NormativeModel
from pcntoolkit.dataio import pretrained_models
from pcntoolkit.dataio.pretrained_models import (
    ModelNotFoundError,
    VersionNotFoundError,
    fetch_correlation_matrix,
    fetch_model,
    list_models,
)

# The smallest model and correlation matrix on SURFdrive, to keep the tests fast.
SMALLEST_MODEL = "meas-fa_atlas-JHU_alg-BLRw"
SMALLEST_CORRMAT = "meas-SCvolume_atlas-aseg_corrmat"


@pytest.fixture(autouse=True)
def local_index(monkeypatch):
    # Reads the pretrained_models.json from the PR that changes it, instead of the one
    # on dev branch
    json_path = Path(pretrained_models.__file__).with_suffix(".json")
    monkeypatch.setattr(pretrained_models, "INDEX_URL", json_path.as_uri())


def test_fetch_model_loads(tmp_path):
    path = fetch_model(SMALLEST_MODEL, save_dir=str(tmp_path))
    assert NormativeModel.load(path).response_vars


def test_fetch_correlation_matrix_loads(tmp_path):
    path = fetch_correlation_matrix(SMALLEST_CORRMAT, save_dir=str(tmp_path))
    assert CorrelationMatrix.load(path).matrix.size > 0


def test_second_fetch_uses_saved_model(tmp_path, monkeypatch):
    first = fetch_model(SMALLEST_MODEL, save_dir=str(tmp_path))

    def fail(*args, **kwargs):
        raise AssertionError("downloaded again")

    monkeypatch.setattr(pretrained_models, "_download_version", fail)
    assert fetch_model(SMALLEST_MODEL, save_dir=str(tmp_path)) == first


def test_wrong_name_suggests_close_match(tmp_path):
    with pytest.raises(ModelNotFoundError, match="Did you mean"):
        fetch_model(SMALLEST_MODEL[:-1], save_dir=str(tmp_path))


def test_wrong_version_lists_available(tmp_path):
    with pytest.raises(VersionNotFoundError, match="Available versions"):
        fetch_model(SMALLEST_MODEL, version="999.0", save_dir=str(tmp_path))


def test_renamed_targets_exist():
    renamed = pretrained_models._load_index()["renamed"]
    names = set(list_models()["name"])
    assert set(renamed.values()) <= names


def test_list_models_filters_category():
    assert set(list_models("correlation_matrices")["category"]) == {
        "correlation_matrices"
    }
    with pytest.raises(ValueError, match="category must be one of"):
        list_models("modls")
