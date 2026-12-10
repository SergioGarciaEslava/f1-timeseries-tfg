import warnings

import numpy as np
import pandas as pd

from src.config import config
from src.train import hyperparameter_search


def _tabla_cv(n_rows: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    speed = rng.uniform(80.0, 300.0, n_rows)
    curvature = rng.uniform(0.0, 0.02, n_rows)
    return pd.DataFrame(
        {
            "LapUID": [f"lap_{idx // 20}" for idx in range(n_rows)],
            "GP": "Bahrain",
            "Driver": "HAM",
            "SampleInLap": np.arange(n_rows) % 20,
            "Speed": speed,
            "Curvature_ahead_50m": curvature,
            config.train.target_column: -200.0 * curvature
            + rng.normal(0.0, 0.1, n_rows),
        }
    )


def _folds(n_rows: int) -> list[tuple[np.ndarray, np.ndarray]]:
    indices = np.arange(n_rows)
    return [(indices[: n_rows // 2], indices[n_rows // 2 :])] * 2


def test_folds_se_preparan_una_vez_con_nombres_de_columna():
    data = _tabla_cv()

    prepared = hyperparameter_search._preparar_folds_escalados(data, _folds(len(data)))

    assert len(prepared) == 2
    x_tr, x_vl, y_tr, y_vl = prepared[0]
    assert isinstance(x_tr, pd.DataFrame)
    assert list(x_tr.columns) == list(x_vl.columns)
    assert "SampleInLap" not in x_tr.columns
    assert len(x_tr) == len(y_tr) and len(x_vl) == len(y_vl)
    np.testing.assert_allclose(x_tr["Speed"].mean(), 0.0, atol=1e-5)


def test_optuna_sin_aviso_de_nombres_de_features(monkeypatch, tmp_path):
    data = _tabla_cv()
    monkeypatch.setattr(config.optuna, "models", ["LightGBM", "XGBoost"])
    monkeypatch.setattr(config.optuna, "n_trials", 1)
    monkeypatch.setattr(config.pipeline, "parallel_workers", 2)
    monkeypatch.setattr(
        hyperparameter_search, "OPTUNA_PARAMS_FILE", tmp_path / "params.json"
    )
    monkeypatch.setattr(
        hyperparameter_search, "OPTUNA_TRIALS_FILE", tmp_path / "trials.csv"
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        best = hyperparameter_search.ejecutar_optuna(data, _folds(len(data)))

    assert set(best) == {"LightGBM", "XGBoost"}
    assert not [w for w in caught if "valid feature names" in str(w.message)]
