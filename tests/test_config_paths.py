from pathlib import Path

from src.config.config import PathConfig


def test_default_paths_use_project_root(monkeypatch):
    monkeypatch.delenv("F1_DATA_DIR", raising=False)
    monkeypatch.delenv("F1_CACHE_DIR", raising=False)

    paths = PathConfig()

    assert paths.cache_dir == paths.project_root / "cache"
    assert paths.data_dir == paths.project_root / "data"
    assert paths.raw_data_dir == paths.data_dir / "raw"
    assert paths.interim_data_dir == paths.data_dir / "interim"
    assert paths.processed_data_dir == paths.data_dir / "processed"
    assert paths.artifacts_dir == paths.data_dir / "artifacts"


def test_env_overrides_propagate_to_derived_directories(tmp_path, monkeypatch):
    custom_data = tmp_path / "custom_data"
    custom_cache = tmp_path / "custom_cache"
    monkeypatch.setenv("F1_DATA_DIR", str(custom_data))
    monkeypatch.setenv("F1_CACHE_DIR", str(custom_cache))

    paths = PathConfig()

    assert paths.cache_dir == custom_cache
    assert paths.data_dir == custom_data
    assert paths.raw_data_dir == custom_data / "raw"
    assert paths.interim_data_dir == custom_data / "interim"
    assert paths.processed_data_dir == custom_data / "processed"
    assert paths.artifacts_dir == custom_data / "artifacts"
    assert paths.models_dir == custom_data / "artifacts" / "models"
    assert paths.anomaly_dir == custom_data / "artifacts" / "anomaly"


def test_blank_env_values_fall_back_to_defaults(monkeypatch):
    monkeypatch.setenv("F1_DATA_DIR", "   ")
    monkeypatch.setenv("F1_CACHE_DIR", "")

    paths = PathConfig()

    assert paths.data_dir == paths.project_root / "data"
    assert paths.cache_dir == paths.project_root / "cache"


def test_env_paths_expand_user_home(monkeypatch):
    monkeypatch.setenv("F1_DATA_DIR", "~/f1_custom_data")
    monkeypatch.setenv("F1_CACHE_DIR", "~/f1_custom_cache")

    paths = PathConfig()

    assert paths.data_dir == Path("~/f1_custom_data").expanduser()
    assert paths.cache_dir == Path("~/f1_custom_cache").expanduser()
