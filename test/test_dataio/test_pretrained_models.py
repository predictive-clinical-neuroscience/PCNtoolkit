"""Tests for downloading pretrained models. They need internet access."""

import pytest

from pcntoolkit import CorrelationMatrix, NormativeModel
from pcntoolkit.dataio import pretrained_models
from pcntoolkit.dataio.pretrained_models import (
    ModelNotFoundError,
    VersionNotFoundError,
    fetch_correlation_matrix,
    fetch_model,
)

# TODO: the smallest model and correlation matrix on SURFdrive, to keep the tests fast.
SMALLEST_MODEL = "TODO"
SMALLEST_CORRMAT = "TODO"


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
