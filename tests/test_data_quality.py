import numpy as np
import pandas as pd

from src.config import config
from src.data.build_base_dataset import construir_datos_base_vuelta
from src.data.quality import (
    COLUMNAS_CALIDAD_DATOS,
    filtrar_muestras_calidad_limpia,
    marcar_calidad_telemetria_vuelta,
)
from src.train import data_loading
from src.train.preprocessing import construir_contrato_features, preparar_variables


def test_construir_datos_base_descarta_ultima_fila_sin_propagar_target():
    total_rows = 15
    distances = [10.0 * index for index in range(total_rows)]
    lap = pd.DataFrame(
        {
            "SampleInLap": list(range(total_rows)),
            "Speed": [108.0] * total_rows,
            "Throttle": [100.0] * total_rows,
            "RPM": [11000.0] * total_rows,
            "Brake": [0] * total_rows,
            "DRS": [0] * total_rows,
            "nGear": [5] * total_rows,
            "X": distances,
            "Y": [0.0] * total_rows,
            "Distance": distances,
        }
    )

    base = construir_datos_base_vuelta(lap)

    # Horizonte de 50 m sobre malla de 10 m => 5 muestras hacia delante: las
    # ultimas 5 filas no tienen futuro y deben descartarse (sin ffill del target).
    assert len(base) == total_rows - config.signal.horizon_steps
    assert base["SampleInLap"].tolist() == list(
        range(total_rows - config.signal.horizon_steps)
    )
    assert base["quality_is_clean"].tolist() == [1] * len(base)


def test_marcar_calidad_detecta_sentinela_y_velocidad_negativa_sin_tiempos():
    lap_data = pd.DataFrame(
        {
            "Speed": [100.0, 100.0, 100.0, 100.0, -1.0, 100.0],
            "Throttle": [50.0, 104.0, 50.0, 50.0, 50.0, 50.0],
            config.train.target_column: [0.0] * 6,
            "y_speed_next": [27.0, 27.0, 27.0, 27.0, -0.5, 27.0],
        }
    )

    marcada = marcar_calidad_telemetria_vuelta(
        lap_data,
        target_column=config.train.target_column,
        grid_step_meters=config.signal.grid_step_meters,
        horizon_meters=config.signal.horizon_meters,
    )

    assert marcada["quality_throttle_sentinel"].tolist() == [0, 1, 0, 0, 0, 0]
    assert marcada["quality_kinematic_inconsistent"].tolist() == [0, 0, 0, 0, 1, 0]
    assert marcada["quality_is_clean"].tolist() == [1, 0, 1, 1, 0, 1]
    for column in COLUMNAS_CALIDAD_DATOS:
        assert str(marcada[column].dtype) == "int8"


def test_marcar_calidad_detecta_inconsistencia_cinematica_espacial():
    total_rows = 10
    elapsed = [0.36 * index for index in range(total_rows)]
    # Forzamos que la fila 4 no avance en tiempo dentro del horizonte: la
    # distancia esperada no puede cubrir 50 m y la muestra queda marcada.
    elapsed[9] = elapsed[4]
    lap_data = pd.DataFrame(
        {
            "Speed": [100.0] * total_rows,
            "ElapsedTime": elapsed,
            config.train.target_column: [0.0] * total_rows,
            "y_speed_next": [27.0] * total_rows,
        }
    )

    marcada = marcar_calidad_telemetria_vuelta(
        lap_data,
        target_column=config.train.target_column,
        grid_step_meters=10.0,
        horizon_meters=50.0,
    )

    assert marcada["quality_kinematic_inconsistent"].tolist()[4] == 1
    assert marcada["quality_kinematic_inconsistent"].tolist()[0] == 0


def test_marcar_calidad_normaliza_quality_raw_gap_existente():
    lap_data = pd.DataFrame(
        {
            "Speed": [100.0, 100.0],
            "Throttle": [50.0, 50.0],
            config.train.target_column: [0.0, 0.0],
            "y_speed_next": [27.0, 27.0],
            "quality_raw_gap": [0, 2],
        }
    )

    marcada = marcar_calidad_telemetria_vuelta(
        lap_data,
        target_column=config.train.target_column,
        grid_step_meters=10.0,
        horizon_meters=50.0,
    )

    assert marcada["quality_raw_gap"].tolist() == [0, 1]
    assert str(marcada["quality_raw_gap"].dtype) == "int8"


def test_filtrar_muestras_calidad_limpia():
    data = pd.DataFrame({"x": [1, 2, 3], "quality_is_clean": [1, 0, 1]})

    filtrada = filtrar_muestras_calidad_limpia(data)

    assert filtrada["x"].tolist() == [1, 3]
    sin_columna = pd.DataFrame({"x": [1]})
    assert filtrar_muestras_calidad_limpia(sin_columna).equals(sin_columna)


def _crear_tabla_entrenamiento() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "LapUID": ["lap_a", "lap_b"],
            "Year": [2021, 2021],
            "GP": ["Bahrain", "Bahrain"],
            "Driver": ["HAM", "HAM"],
            "Team": ["Mercedes", "Mercedes"],
            "Compound": ["SOFT", "SOFT"],
            "FreshTyre": [True, True],
            "LapNumber": [1, 2],
            "SampleInLap": [0, 1],
            "Time": [0.0, 1.0],
            "ElapsedTime": [0.0, 1.0],
            "Distance": [0.0, 10.0],
            "X": [0.0, 1.0],
            "Y": [0.0, 1.0],
            config.train.target_column: [25.0, 26.0],
            "y_physics_baseline": [1.0, 2.0],
            "y_speed_next": [2.0, 3.0],
            "Speed": [100.0, 110.0],
            "quality_throttle_sentinel": [0, 0],
            "quality_raw_gap": [0, 0],
            "quality_kinematic_inconsistent": [0, 0],
            "quality_is_clean": [1, 1],
        }
    )


def test_preparar_variables_elimina_columnas_de_calidad_y_tiempo():
    train_data = _crear_tabla_entrenamiento()
    test_data = _crear_tabla_entrenamiento()

    x_train, x_test, _, _, _ = preparar_variables(train_data, test_data)

    columnas_excluidas = COLUMNAS_CALIDAD_DATOS + [
        "Time",
        "ElapsedTime",
        "SampleInLap",
        "Distance",
        "X",
        "Y",
        "y_physics_baseline",
        "y_speed_next",
    ]
    for column in columnas_excluidas:
        assert column not in x_train.columns
        assert column not in x_test.columns


def test_construir_contrato_features_no_incluye_calidad_ni_tiempo():
    train_data = _crear_tabla_entrenamiento()
    x_train, _, _, _, _ = preparar_variables(train_data, _crear_tabla_entrenamiento())

    contrato = construir_contrato_features(train_data, x_train)

    columnas_excluidas = COLUMNAS_CALIDAD_DATOS + [
        "Time",
        "ElapsedTime",
        "SampleInLap",
        "Distance",
        "X",
        "Y",
        "y_physics_baseline",
        "y_speed_next",
    ]
    for column in columnas_excluidas:
        assert column not in contrato["training_columns"]
    for column in contrato["encoded_feature_order"]:
        assert not column.startswith("quality_")
        assert column != "Time"


def test_frenada_fuerte_fisicamente_consistente_no_se_marca_inconsistente():
    # Frenada realista de horquilla: 50 m/s (180 km/h) -> 10 m/s (36 km/h) en 50 m.
    ds = 10.0
    v0 = 50.0
    a = -24.0
    distances = np.arange(6, dtype=float) * ds
    speeds_mps = np.sqrt(v0**2 + 2.0 * a * distances)
    elapsed = (speeds_mps - v0) / a
    lap_data = pd.DataFrame(
        {
            "Speed": speeds_mps * 3.6,
            "ElapsedTime": elapsed,
            config.train.target_column: [0.0, np.nan, np.nan, np.nan, np.nan, np.nan],
        }
    )

    marcada = marcar_calidad_telemetria_vuelta(
        lap_data,
        target_column=config.train.target_column,
        grid_step_meters=ds,
        horizon_meters=50.0,
    )

    assert marcada["quality_kinematic_inconsistent"].iloc[0] == 0
    assert marcada["quality_is_clean"].iloc[0] == 1


def test_obtener_columnas_entrenamiento_conserva_sample_in_lap_para_metadatos(
    monkeypatch,
):
    schema = [
        "LapUID",
        "Year",
        "GP",
        "Driver",
        "LapNumber",
        "SampleInLap",
        "Distance",
        "X",
        "Y",
        "ElapsedTime",
        "Speed",
        "y_physics_baseline",
        "y_speed_next",
        config.train.target_column,
        *COLUMNAS_CALIDAD_DATOS,
    ]
    monkeypatch.setattr(data_loading, "_nombres_esquema_final", lambda: schema)
    monkeypatch.setattr(data_loading, "TRAIN_TSFEL_MAX_FEATURES", 0)

    loaded_columns = data_loading.obtener_columnas_entrenamiento()

    assert "SampleInLap" in loaded_columns
    for excluded in [
        "Distance",
        "X",
        "Y",
        "ElapsedTime",
        "y_physics_baseline",
        "y_speed_next",
        *COLUMNAS_CALIDAD_DATOS,
    ]:
        assert excluded not in loaded_columns

    train_data = _crear_tabla_entrenamiento()[
        [col for col in loaded_columns if col in _crear_tabla_entrenamiento().columns]
    ]
    x_train, _, _, _, test_info = preparar_variables(train_data, train_data)
    assert "SampleInLap" not in x_train.columns
    assert "SampleInLap" in test_info.columns
