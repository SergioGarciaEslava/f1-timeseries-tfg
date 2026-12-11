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
    # La recuperacion -1 -> 100 km/h en 10 m (+38.6 m/s^2) es un pico imposible:
    # se marca la fila 5, sus hombros (3-4) y el origen de horizonte (fila 0).
    assert marcada["quality_speed_spike"].tolist() == [1, 0, 0, 1, 1, 1]
    assert marcada["quality_is_clean"].tolist() == [0, 0, 1, 0, 0, 0]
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
            "quality_position_stale": [0, 0],
            "quality_car_data_frozen": [0, 0],
            "quality_kinematic_inconsistent": [0, 0],
            "quality_speed_spike": [0, 0],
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


def _marcar_con_aceleracion(acceleration: list[float]) -> pd.DataFrame:
    n_rows = len(acceleration)
    lap_data = pd.DataFrame(
        {
            "Speed": [150.0] * n_rows,
            "Acceleration": acceleration,
            config.train.target_column: [0.0] * n_rows,
        }
    )
    return marcar_calidad_telemetria_vuelta(
        lap_data,
        target_column=config.train.target_column,
        grid_step_meters=10.0,
        horizon_meters=50.0,
    )


def test_pico_velocidad_positivo_marca_muestra_y_su_origen_de_horizonte():
    acceleration = [0.0] * 12
    acceleration[8] = 30.0  # > 25 m/s^2

    marcada = _marcar_con_aceleracion(acceleration)

    # Zona del pico 6-10 (8 +- 2 hombros) y sus origenes de horizonte 1-5
    # (5 muestras = 50 m atras).
    expected = [0] + [1] * 10 + [0]
    assert marcada["quality_speed_spike"].tolist() == expected
    assert marcada["quality_is_clean"].tolist() == [1 - flag for flag in expected]
    assert str(marcada["quality_speed_spike"].dtype) == "int8"


def test_pico_velocidad_negativo_bajo_limite_de_frenada():
    acceleration = [0.0] * 8
    acceleration[2] = -75.0  # < -65 m/s^2

    marcada = _marcar_con_aceleracion(acceleration)

    # Sin muestras 5 pasos atras (indices negativos): solo la zona 0-4 del pico.
    assert marcada["quality_speed_spike"].tolist() == [1, 1, 1, 1, 1, 0, 0, 0]


def test_frenada_fuerte_normal_no_se_marca_como_pico():
    marcada = _marcar_con_aceleracion([0.0, -35.0, -35.0, -35.0, 0.0, 0.0, 0.0])

    assert marcada["quality_speed_spike"].tolist() == [0] * 7
    assert marcada["quality_is_clean"].tolist() == [1] * 7


def test_pico_velocidad_se_calcula_desde_speed_sin_columna_aceleracion():
    # Pico de un paquete de OpenF1: 176 -> 311 -> 155 km/h sobre malla de 10 m.
    speeds = [176.0] * 7 + [311.0, 155.0] + [155.0] * 3
    lap_data = pd.DataFrame(
        {
            "Speed": speeds,
            config.train.target_column: [0.0] * len(speeds),
        }
    )

    marcada = marcar_calidad_telemetria_vuelta(
        lap_data,
        target_column=config.train.target_column,
        grid_step_meters=10.0,
        horizon_meters=50.0,
    )

    flags = marcada["quality_speed_spike"].tolist()
    # Subida (+253 m/s^2) en 7 y caida (-280 m/s^2) en 8: zona 5-10 con hombros
    # y sus origenes de horizonte 0-5.
    assert [idx for idx, flag in enumerate(flags) if flag] == list(range(11))


def _marcar_con_pedales(
    acceleration: list[float], throttle: float, brake: int
) -> pd.DataFrame:
    n_rows = len(acceleration)
    lap_data = pd.DataFrame(
        {
            "Speed": [150.0] * n_rows,
            "Acceleration": acceleration,
            "Throttle": [throttle] * n_rows,
            "Brake": [brake] * n_rows,
            config.train.target_column: [0.0] * n_rows,
        }
    )
    return marcar_calidad_telemetria_vuelta(
        lap_data,
        target_column=config.train.target_column,
        grid_step_meters=10.0,
        horizon_meters=50.0,
    )


def test_deceleracion_con_gas_a_fondo_marca_hombros_y_origen_de_horizonte():
    acceleration = [0.0] * 16
    acceleration[10] = -54.0  # dentro de [-65, 25] pero imposible a gas completo

    marcada = _marcar_con_pedales(acceleration, throttle=100.0, brake=0)

    flags = marcada["quality_speed_spike"].tolist()
    # Zona 8-12 (hombros +-2) y origenes de horizonte 3-7 (5 muestras atras).
    assert [idx for idx, flag in enumerate(flags) if flag] == list(range(3, 13))
    assert marcada["quality_is_clean"].tolist() == [1 - flag for flag in flags]


def test_frenada_f1_real_de_menos_54_6_queda_limpia():
    # Patron BOR vuelta 5: -54.6 m/s^2 con freno pisado y sin gas.
    acceleration = [0.0] * 4 + [-54.6] * 3 + [0.0] * 9

    marcada = _marcar_con_pedales(acceleration, throttle=0.0, brake=1)

    assert marcada["quality_speed_spike"].tolist() == [0] * 16
    assert marcada["quality_is_clean"].tolist() == [1] * 16


def test_car_data_congelado_heredado_se_propaga_al_origen_de_horizonte():
    frozen = [0] * 12
    frozen[8] = 1
    lap_data = pd.DataFrame(
        {
            "Speed": [150.0] * 12,
            "quality_car_data_frozen": frozen,
            config.train.target_column: [0.0] * 12,
        }
    )

    marcada = marcar_calidad_telemetria_vuelta(
        lap_data, grid_step_meters=10.0, horizon_meters=50.0
    )

    flags = marcada["quality_car_data_frozen"].tolist()
    assert [idx for idx, flag in enumerate(flags) if flag] == [3, 8]
    assert str(marcada["quality_car_data_frozen"].dtype) == "int8"
    assert marcada["quality_is_clean"].tolist() == [1 - flag for flag in flags]


def test_posicion_ausente_o_congelada_marca_obsoleta():
    lap_data = pd.DataFrame(
        {
            "Speed": [150.0, 150.0, 150.0, 150.0, 10.0, 10.0],
            "X": [0.0, 10.0, 10.0, np.nan, 50.0, 50.0],
            "Y": [0.0, 10.0, 10.0, 30.0, 50.0, 50.0],
            config.train.target_column: [0.0] * 6,
        }
    )

    marcada = marcar_calidad_telemetria_vuelta(lap_data)

    # Fila 2 congelada a 150 km/h, fila 3 sin X; fila 5 repite XY a 10 km/h (parado).
    assert marcada["quality_position_stale"].tolist() == [0, 0, 1, 1, 0, 0]
