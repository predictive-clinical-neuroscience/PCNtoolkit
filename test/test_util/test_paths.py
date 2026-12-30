import os

from pcntoolkit.util import paths


def test_get_default_home_dir_uses_env(monkeypatch, tmp_path):
    custom_home = tmp_path / "custom_pcn_home"
    monkeypatch.setenv("PCN_HOME_DIR", str(custom_home))

    assert paths.get_default_home_dir() == str(custom_home)


def test_get_default_home_dir_fallback_on_permission_error(monkeypatch, tmp_path):
    monkeypatch.delenv("PCN_HOME_DIR", raising=False)
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    def raise_perm(*args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr(os, "makedirs", raise_perm)

    assert paths.get_default_home_dir() == "./pcntoolkit"


def test_get_save_subdirs(tmp_path):
    base = tmp_path / "run_1"
    model_dir, results_dir, plots_dir = paths.get_save_subdirs(str(base))

    assert model_dir == str(base / "model")
    assert results_dir == str(base / "results")
    assert plots_dir == str(base / "plots")


def test_ensure_dir_exists(tmp_path):
    target = tmp_path / "nested" / "dir"
    paths.ensure_dir_exists(str(target))

    assert target.is_dir()
