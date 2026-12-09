import pandas as pd

from src.config import config
from src.data.build_base_dataset import construir_datos_base_vuelta
from src.data.quality import (
    COLUMNAS_CALIDAD_DATOS,
    detectar_huecos_temporales_brutos,
    filtrar_muestras_calidad_limpia,
    marcar_calidad_telemetria_vuelta,
)
from src.train.preprocessing import construir_contrato_features, preparar_variables


def _resampled(values: list[float]) -> pd.Series:
    return pd.Series(values, dtype="float64")


_RAW_DATETIMES = [
    "2021-03-28 15:00:00",
    "2021-03-28 15:00:00.25",
    "2021-03-28 15:00:01.25",
]
_RESAMPLED_DATETIMES = [
    "2021-03-28 15:00:00",
    "2021-03-28 15:00:00.25",
    "2021-03-28 15:00:00.75",
    "2021-03-28 15:00:01.25",
]


def test_detectar_huecos_marca_gap_mayor_de_0_6s():
    raw = pd.DataFrame({"Time": [0.0, 0.25, 1.25, 1.5]})
    resampled = _resampled([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])

    flags = detectar_huecos_temporales_brutos(raw, resampled)

    assert flags.tolist() == [0, 1, 1, 1, 1, 1, 0]
    assert str(flags.dtype) == "int8"


def test_detectar_huecos_ignora_feed_limpio_de_0_25s():
    raw = pd.DataFrame({"Time": [0.0, 0.25, 0.5, 0.75, 1.0]})
    resampled = _resampled([0.0, 0.25, 0.5, 0.75, 1.0])

    flags = detectar_huecos_temporales_brutos(raw, resampled)

    assert flags.tolist() == [0, 0, 0, 0, 0]


def test_detectar_huecos_usa_date_cuando_los_dtypes_coinciden():
    raw = pd.DataFrame({"Date": pd.to_datetime(_RAW_DATETIMES, format="mixed")})
    resampled = pd.Series(pd.to_datetime(_RESAMPLED_DATETIMES, format="mixed"))

    flags = detectar_huecos_temporales_brutos(raw, resampled)

    assert flags.tolist() == [0, 1, 1, 1]


def test_detectar_huecos_con_entradas_vacias_devuelve_ceros():
    resampled = _resampled([0.0, 1.0])

    flags = detectar_huecos_temporales_brutos(pd.DataFrame(), resampled)

    assert flags.tolist() == [0, 0]


def test_detectar_huecos_soporta_distinta_precision_datetime_sin_mezclar_con_time():
    raw = pd.DataFrame(
        {
            "Date": pd.to_datetime(_RAW_DATETIMES, format="mixed").as_unit("ns"),
            "Time": pd.to_timedelta([0.0, 0.25, 1.25], unit="s"),
        }
    )
    resampled = pd.Series(
        pd.to_datetime(_RESAMPLED_DATETIMES, format="mixed").as_unit("us")
    )

    flags = detectar_huecos_temporales_brutos(raw, resampled)

    assert flags.tolist() == [0, 1, 1, 1]


def test_detectar_huecos_soporta_utc_contra_datetime_naive():
    raw = pd.DataFrame(
        {"Date": pd.to_datetime(_RAW_DATETIMES, format="mixed", utc=True)}
    )
    resampled = pd.Series(pd.to_datetime(_RESAMPLED_DATETIMES, format="mixed"))

    flags = detectar_huecos_temporales_brutos(raw, resampled)

    assert flags.tolist() == [0, 1, 1, 1]


def test_construir_datos_base_descarta_ultima_fila_sin_propagar_target():
    lap = pd.DataFrame(
        {
            "SampleInLap": [0, 1, 2, 3, 4],
            "Speed": [108.0, 108.0, 108.0, 108.0, 108.0],
            "Throttle": [100.0, 100.0, 100.0, 100.0, 100.0],
            "RPM": [11000.0, 11000.0, 11000.0, 11000.0, 11000.0],
            "Brake": [0, 0, 0, 0, 0],
            "DRS": [0, 0, 0, 0, 0],
            "nGear": [5, 5, 5, 5, 5],
            "X": [0.0, 30.0, 60.0, 90.0, 120.0],
            "Y": [0.0, 0.0, 0.0, 0.0, 0.0],
            "Distance": [0.0, 30.0, 60.0, 90.0, 120.0],
        }
    )

    base = construir_datos_base_vuelta(lap)

    # Con target_seconds=1 a 1 Hz la ultima fila (SampleInLap=4) no tiene
    # distancia futura y debe descartarse en lugar de rellenarse con ffill().
    assert len(base) == 4
    assert base["SampleInLap"].tolist() == [0, 1, 2, 3]
    assert base["quality_is_clean"].tolist() == [1, 1, 1, 1]


def test_marcar_calidad_detecta_sentinela_negativos_y_cinematica():
    lap_data = pd.DataFrame(
        {
            "Speed": [100.0, 100.0, 100.0, 100.0, 100.0],
            "Throttle": [50.0, 104.0, 50.0, 50.0, 50.0],
            "y_delta_d_1s": [30.0, 30.0, -1.0, 40.0, 28.0],
        }
    )

    marcada = marcar_calidad_telemetria_vuelta(
        lap_data,
        target_column="y_delta_d_1s",
        target_seconds=1,
        sample_rate_hz=1,
    )

    assert marcada["quality_throttle_sentinel"].tolist() == [0, 1, 0, 0, 0]
    assert marcada["quality_kinematic_inconsistent"].tolist() == [0, 0, 1, 1, 0]
    assert marcada["quality_is_clean"].tolist() == [1, 0, 0, 0, 1]
    for column in COLUMNAS_CALIDAD_DATOS:
        assert str(marcada[column].dtype) == "int8"


def test_marcar_calidad_normaliza_quality_raw_gap_existente():
    lap_data = pd.DataFrame(
        {
            "Speed": [100.0, 100.0],
            "Throttle": [50.0, 50.0],
            "y_delta_d_1s": [28.0, 28.0],
            "quality_raw_gap": [0, 2],
        }
    )

    marcada = marcar_calidad_telemetria_vuelta(
        lap_data,
        target_column="y_delta_d_1s",
        target_seconds=1,
        sample_rate_hz=1,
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
            config.train.target_column: [25.0, 26.0],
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

    for column in COLUMNAS_CALIDAD_DATOS + ["Time"]:
        assert column not in x_train.columns
        assert column not in x_test.columns


def test_construir_contrato_features_no_incluye_calidad_ni_tiempo():
    train_data = _crear_tabla_entrenamiento()
    x_train, _, _, _, _ = preparar_variables(train_data, _crear_tabla_entrenamiento())

    contrato = construir_contrato_features(train_data, x_train)

    for column in COLUMNAS_CALIDAD_DATOS + ["Time"]:
        assert column not in contrato["training_columns"]
    for column in contrato["encoded_feature_order"]:
        assert not column.startswith("quality_")
        assert column != "Time"
