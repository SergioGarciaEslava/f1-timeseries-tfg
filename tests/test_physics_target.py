import numpy as np
import pandas as pd

from src.config import config
from src.data.features import (
    anadir_columna_objetivo,
    anadir_variables_fisicas,
)
from src.data.quality import COLUMNAS_CALIDAD_DATOS
from src.train.preprocessing import construir_contrato_features, preparar_variables


def _vuelta_aceleracion_constante(
    n_rows: int = 40,
    grid_step: float = 10.0,
    v0: float = 20.0,
    acceleration: float = 2.0,
) -> pd.DataFrame:
    distances = np.arange(n_rows, dtype=float) * grid_step
    speeds_mps = np.sqrt(v0**2 + 2.0 * acceleration * distances)
    return pd.DataFrame(
        {
            "SampleInLap": np.arange(n_rows),
            "Distance": distances,
            "X": distances,
            "Y": np.zeros(n_rows),
            "Speed": speeds_mps * 3.6,
        }
    )


def test_target_residual_es_cero_con_aceleracion_constante():
    lap = _vuelta_aceleracion_constante()
    ds = config.signal.grid_step_meters
    # Conocemos la aceleracion exacta: la fisica Torricelli debe reproducir
    # exactamente la velocidad futura en toda la vuelta.
    lap["Acceleration"] = 2.0

    with_target = anadir_columna_objetivo(
        lap,
        grid_step_meters=ds,
        horizon_meters=config.signal.horizon_meters,
    )

    residual = with_target["y_speed_residual_mps"].dropna()
    assert not residual.empty
    np.testing.assert_allclose(residual.to_numpy(), 0.0, atol=1e-8)


def test_primera_aceleracion_es_causal_cero():
    lap = _vuelta_aceleracion_constante()

    with_physics = anadir_variables_fisicas(
        lap, grid_step_meters=config.signal.grid_step_meters
    )

    assert with_physics["Acceleration"].iloc[0] == 0.0


def test_frenada_produce_residuo_negativo_coherente():
    speeds_kmh = [108.0] * 10 + [72.0] * 10 + [54.0] * 10
    distances = np.arange(len(speeds_kmh), dtype=float) * 10.0
    lap = pd.DataFrame(
        {
            "SampleInLap": np.arange(len(speeds_kmh)),
            "Distance": distances,
            "X": distances,
            "Y": np.zeros(len(speeds_kmh)),
            "Speed": speeds_kmh,
        }
    )

    with_physics = anadir_variables_fisicas(lap, grid_step_meters=10.0)
    with_target = anadir_columna_objetivo(
        with_physics, grid_step_meters=10.0, horizon_meters=50.0
    )

    np.testing.assert_allclose(
        with_target["y_speed_residual_mps"],
        with_target["y_speed_next"] - with_target["y_physics_baseline"],
        equal_nan=True,
    )
    assert (with_target["y_speed_residual_mps"].dropna() < -0.5).any()


def test_baseline_fisico_se_recorta_a_cero_sin_nan():
    lap = pd.DataFrame(
        {
            "Speed": [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
            "Acceleration": [-10.0, -10.0, -10.0, -10.0, -10.0, -10.0],
        }
    )

    with_target = anadir_columna_objetivo(
        lap, grid_step_meters=10.0, horizon_meters=50.0
    )

    assert not with_target["y_physics_baseline"].isna().any()
    np.testing.assert_allclose(with_target["y_physics_baseline"].to_numpy(), 0.0)


def _tabla_contrato() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "LapUID": ["2021_Bahrain_HAM_lap_1", "2021_Bahrain_HAM_lap_1"],
            "Year": [2021, 2021],
            "GP": ["Bahrain", "Bahrain"],
            "Driver": ["HAM", "HAM"],
            "Team": ["Mercedes", "Mercedes"],
            "Compound": ["SOFT", "SOFT"],
            "FreshTyre": [True, True],
            "LapNumber": [1, 1],
            "SampleInLap": [0, 1],
            "ElapsedTime": [0.0, 0.36],
            "Distance": [0.0, 10.0],
            "X": [0.0, 1.0],
            "Y": [0.0, 1.0],
            "y_physics_baseline": [27.0, 28.0],
            "y_speed_next": [30.0, 31.0],
            "Speed": [100.0, 120.0],
            "Curvature_ahead_50m": [0.0, 0.02],
            config.train.target_column: [3.0, 3.0],
            "quality_throttle_sentinel": [0, 0],
            "quality_raw_gap": [0, 0],
            "quality_kinematic_inconsistent": [0, 0],
            "quality_speed_spike": [0, 0],
            "quality_is_clean": [1, 1],
        }
    )


def test_columnas_posicionales_y_diagnosticas_no_entran_en_features():
    train_data = _tabla_contrato()
    x_train, x_test, _, _, _ = preparar_variables(train_data, _tabla_contrato())
    contrato = construir_contrato_features(train_data, x_train)

    excluidas = [
        "SampleInLap",
        "Distance",
        "X",
        "Y",
        "ElapsedTime",
        "y_physics_baseline",
        "y_speed_next",
        *COLUMNAS_CALIDAD_DATOS,
    ]
    for column in excluidas:
        assert column not in x_train.columns
        assert column not in x_test.columns
        assert column not in contrato["training_columns"]
        assert column not in contrato["encoded_feature_order"]
    for column in contrato["encoded_feature_order"]:
        assert not column.startswith("quality_")


def test_horizonte_no_multiplo_y_curvatura_con_signo_en_aceleracion_lateral():
    lap = _vuelta_aceleracion_constante(
        n_rows=20, grid_step=10.0, v0=20.0, acceleration=2.0
    )
    lap["Curvature"] = -0.01

    with_physics = anadir_variables_fisicas(lap, grid_step_meters=10.0)
    expected_lat = (lap["Speed"].to_numpy() / 3.6) ** 2 * 0.01
    np.testing.assert_allclose(
        with_physics["LateralAcceleration"].to_numpy(), expected_lat
    )

    with_physics["Acceleration"] = 2.0
    # horizon=55 m con ds=10 m -> steps_ahead=6 -> distancia efectiva 60 m.
    with_target = anadir_columna_objetivo(
        with_physics, grid_step_meters=10.0, horizon_meters=55.0
    )
    residual = with_target["y_speed_residual_mps"].dropna()
    np.testing.assert_allclose(residual.to_numpy(), 0.0, atol=1e-8)
