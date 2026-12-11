import warnings

import numpy as np
import pandas as pd
import pytest

from src.config import config
from src.data.splitting import dividir_por_circuito_reservado
from src.train.benchmark_logo import evaluar_benchmark_leave_one_gp_out
from src.train.preprocessing import preparar_variables


def _metadatos_multi_gp() -> pd.DataFrame:
    filas = [
        {"LapUID": "2021_Bahrain_HAM_lap_1", "Year": 2021, "GP": "Bahrain"},
        {"LapUID": "2021_Bahrain_HAM_lap_2", "Year": 2021, "GP": "Bahrain"},
        {"LapUID": "2021_Sao_Paulo_HAM_lap_1", "Year": 2021, "GP": "Sao Paulo"},
        {"LapUID": "2021_Sao_Paulo_VER_lap_1", "Year": 2021, "GP": "Sao_Paulo"},
        {"LapUID": "2021_Monaco_HAM_lap_1", "Year": 2021, "GP": "Monaco"},
    ]
    return pd.DataFrame(filas)


def test_dividir_por_circuito_reservado_es_disjunto_y_normaliza_gp():
    metadatos = _metadatos_multi_gp()

    train_laps, test_laps = dividir_por_circuito_reservado(metadatos, ["Sao_Paulo"])

    assert set(test_laps) == {
        "2021_Sao_Paulo_HAM_lap_1",
        "2021_Sao_Paulo_VER_lap_1",
    }
    assert set(train_laps) == {
        "2021_Bahrain_HAM_lap_1",
        "2021_Bahrain_HAM_lap_2",
        "2021_Monaco_HAM_lap_1",
    }
    assert set(train_laps).isdisjoint(set(test_laps))
    assert train_laps == [
        "2021_Bahrain_HAM_lap_1",
        "2021_Bahrain_HAM_lap_2",
        "2021_Monaco_HAM_lap_1",
    ]


def test_dividir_por_circuito_reservado_rechaza_splits_vacios():
    metadatos = _metadatos_multi_gp()

    with pytest.raises(ValueError):
        dividir_por_circuito_reservado(metadatos, [])

    with pytest.raises(ValueError):
        dividir_por_circuito_reservado(metadatos, ["Spain"])


def _dataset_fisico_multi_gp(
    gps: list[str],
    laps_por_gp: int = 2,
    filas_por_vuelta: int = 200,
) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    frames: list[pd.DataFrame] = []
    for gp_index, gp in enumerate(gps):
        for lap_number in range(1, laps_por_gp + 1):
            curvature_ahead = rng.uniform(0.0, 0.05, size=filas_por_vuelta)
            target = -6.0 * curvature_ahead + rng.normal(
                scale=0.05, size=filas_por_vuelta
            )
            frames.append(
                pd.DataFrame(
                    {
                        "LapUID": [f"2021_{gp}_HAM_lap_{lap_number}"]
                        * filas_por_vuelta,
                        "Year": 2021,
                        "GP": gp,
                        "Driver": "HAM",
                        "Team": "Mercedes",
                        "Compound": "SOFT",
                        "FreshTyre": True,
                        "LapNumber": lap_number,
                        "SampleInLap": np.arange(filas_por_vuelta),
                        "Distance": np.arange(filas_por_vuelta, dtype=float) * 10.0,
                        "X": np.arange(filas_por_vuelta, dtype=float),
                        "Y": np.zeros(filas_por_vuelta),
                        "ElapsedTime": np.arange(filas_por_vuelta, dtype=float) * 0.3,
                        "Speed": 100.0
                        + gp_index
                        + rng.normal(scale=0.5, size=filas_por_vuelta),
                        "Curvature_ahead_50m": curvature_ahead,
                        "y_physics_baseline": np.full(filas_por_vuelta, 30.0),
                        "y_speed_next": np.full(filas_por_vuelta, 30.0),
                        config.train.target_column: target,
                        "quality_throttle_sentinel": np.zeros(
                            filas_por_vuelta, dtype=int
                        ),
                        "quality_raw_gap": np.zeros(filas_por_vuelta, dtype=int),
                        "quality_position_stale": np.zeros(filas_por_vuelta, dtype=int),
                        "quality_car_data_frozen": np.zeros(
                            filas_por_vuelta, dtype=int
                        ),
                        "quality_kinematic_inconsistent": np.zeros(
                            filas_por_vuelta, dtype=int
                        ),
                        "quality_speed_spike": np.zeros(filas_por_vuelta, dtype=int),
                        "quality_is_clean": np.ones(filas_por_vuelta, dtype=int),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def test_logo_ml_supera_baseline_fisico_en_circuito_no_visto():
    data = _dataset_fisico_multi_gp(["Bahrain", "Monaco", "Spain"])

    summary = evaluar_benchmark_leave_one_gp_out(
        data,
        held_out_gps=["Monaco"],
        model_name="LightGBM",
    )

    assert len(summary) == 1
    fila = summary.iloc[0]
    assert fila["held_out_gp"] == "Monaco"
    assert fila["test_rows"] > 0
    assert fila["ml_RMSE"] < fila["physics_RMSE"]
    assert fila["rmse_improvement_pct"] > 0


def test_logo_no_expone_gp_ni_columnas_posicionales_al_modelo():
    data = _dataset_fisico_multi_gp(["Bahrain", "Monaco", "Spain"])
    train_laps, test_laps = dividir_por_circuito_reservado(data, ["Monaco"])
    train_df = data[data["LapUID"].isin(train_laps)]
    test_df = data[data["LapUID"].isin(test_laps)]

    x_train, x_test, _, _, _ = preparar_variables(train_df, test_df, drop_extra=["GP"])

    for column in ["GP", "SampleInLap", "Distance", "X", "Y", "ElapsedTime"]:
        assert column not in x_train.columns
        assert column not in x_test.columns
    assert not any(column.startswith("GP_") for column in x_train.columns)


def test_logo_sin_warning_lightgbm_y_tolera_inf_o_nan():
    data = _dataset_fisico_multi_gp(["Bahrain", "Monaco", "Spain"])
    data.loc[0, "Speed"] = np.inf
    data.loc[1, "Curvature_ahead_50m"] = np.nan

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        summary = evaluar_benchmark_leave_one_gp_out(
            data,
            held_out_gps=["Monaco"],
            model_name="LightGBM",
        )

    assert len(summary) == 1
    assert summary.iloc[0]["ml_RMSE"] < summary.iloc[0]["physics_RMSE"]
    lgbm_warnings = [
        w for w in caught if "does not have valid feature names" in str(w.message)
    ]
    assert not lgbm_warnings
