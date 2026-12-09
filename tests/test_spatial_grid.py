import numpy as np
import pandas as pd

from src.data.cleaning import unir_meteorologia_en_vuelta
from src.data.spatial_grid import remuestrear_vuelta_en_malla_espacial


def _tiempos_segundos(seconds: list[float]) -> pd.Series:
    return pd.to_timedelta(seconds, unit="s")


def _car_data_continua() -> tuple[pd.DataFrame, pd.DataFrame]:
    distances = np.array([0.0, 15.0, 40.0, 55.0, 80.0])
    times = distances / 20.0
    car_data = pd.DataFrame(
        {
            "Time": _tiempos_segundos(times.tolist()),
            "Distance": distances,
            "Speed": 100.0 + 2.0 * distances,
            "Throttle": distances,
            "RPM": 1000.0 + 10.0 * distances,
        }
    )
    position_data = pd.DataFrame(
        {
            "Time": _tiempos_segundos(times.tolist()),
            "X": 2.0 * distances,
            "Y": 3.0 * distances,
        }
    )
    return car_data, position_data


def test_interpola_canales_continuos_en_malla_de_10m():
    car_data, position_data = _car_data_continua()

    telemetry = remuestrear_vuelta_en_malla_espacial(car_data, position_data)

    assert telemetry["Distance"].tolist() == [
        0.0,
        10.0,
        20.0,
        30.0,
        40.0,
        50.0,
        60.0,
        70.0,
        80.0,
    ]
    np.testing.assert_allclose(
        telemetry.loc[telemetry["Distance"] == 10.0, "Speed"].iloc[0], 120.0
    )
    np.testing.assert_allclose(
        telemetry.loc[telemetry["Distance"] == 10.0, "Throttle"].iloc[0], 10.0
    )
    np.testing.assert_allclose(
        telemetry.loc[telemetry["Distance"] == 10.0, "RPM"].iloc[0], 1100.0
    )
    np.testing.assert_allclose(
        telemetry.loc[telemetry["Distance"] == 10.0, "X"].iloc[0], 20.0
    )
    np.testing.assert_allclose(
        telemetry.loc[telemetry["Distance"] == 10.0, "Y"].iloc[0], 30.0
    )
    np.testing.assert_allclose(
        telemetry.loc[telemetry["Distance"] == 10.0, "ElapsedTime"].iloc[0], 0.5
    )
    assert telemetry["SampleInLap"].tolist() == list(range(9))


def test_interpola_discretos_con_valor_previo_sin_fracciones():
    distances = np.array([0.0, 25.0, 40.0])
    car_data = pd.DataFrame(
        {
            "Time": _tiempos_segundos((distances / 20.0).tolist()),
            "Distance": distances,
            "Speed": [100.0, 100.0, 100.0],
            "Brake": [0, 1, 0],
            "DRS": [0, 12, 0],
            "nGear": [3, 5, 2],
        }
    )

    telemetry = remuestrear_vuelta_en_malla_espacial(car_data)

    assert telemetry["Distance"].tolist() == [0.0, 10.0, 20.0, 30.0, 40.0]
    assert telemetry["nGear"].tolist() == [3, 3, 3, 5, 2]
    assert telemetry["Brake"].tolist() == [0, 0, 0, 1, 0]
    assert telemetry["DRS"].tolist() == [0, 0, 0, 12, 0]
    assert str(telemetry["nGear"].dtype) == "int8"
    assert str(telemetry["Brake"].dtype) == "int8"
    assert str(telemetry["DRS"].dtype) == "int16"
    # Ningun valor intermedio fraccionario: los cambios de marcha son exactos.
    assert set(telemetry["nGear"]).issubset({3, 5, 2})


def test_hueco_bruto_mayor_de_0_6s_marca_malla_dentro_del_intervalo():
    car_data = pd.DataFrame(
        {
            "Time": _tiempos_segundos([0.0, 0.25, 0.5, 2.0, 2.25]),
            "Distance": [0.0, 10.0, 20.0, 80.0, 90.0],
            "Speed": [100.0] * 5,
        }
    )

    telemetry = remuestrear_vuelta_en_malla_espacial(car_data, max_raw_gap_seconds=0.6)

    assert telemetry["quality_raw_gap"].tolist() == [0, 0, 1, 1, 1, 1, 1, 1, 1, 0]
    assert str(telemetry["quality_raw_gap"].dtype) == "int8"


def test_feed_limpio_de_0_25s_no_marca_ningun_hueco():
    car_data = pd.DataFrame(
        {
            "Time": _tiempos_segundos([0.0, 0.25, 0.5, 0.75, 1.0]),
            "Distance": [0.0, 10.0, 20.0, 30.0, 40.0],
            "Speed": [100.0] * 5,
        }
    )

    telemetry = remuestrear_vuelta_en_malla_espacial(car_data, max_raw_gap_seconds=0.6)

    assert telemetry["quality_raw_gap"].tolist() == [0, 0, 0, 0, 0]


def test_reconstruye_time_monotono_para_merge_meteorologico():
    car_data, position_data = _car_data_continua()

    telemetry = remuestrear_vuelta_en_malla_espacial(car_data, position_data)

    assert pd.api.types.is_timedelta64_dtype(telemetry["Time"])
    assert telemetry["Time"].is_monotonic_increasing
    weather = pd.DataFrame(
        {
            "Time": _tiempos_segundos([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
            "AirTemp": [20.0, 21.0, 22.0, 23.0, 24.0, 25.0],
        }
    )
    merged = pd.merge_asof(
        telemetry.sort_values("Time"),
        weather.sort_values("Time"),
        on="Time",
        direction="backward",
    )
    assert len(merged) == len(telemetry)


def test_devuelve_vacio_si_no_hay_filas_o_el_span_es_menor_que_el_paso():
    unica_fila = pd.DataFrame(
        {
            "Time": _tiempos_segundos([0.0]),
            "Distance": [0.0],
            "Speed": [100.0],
        }
    )
    assert remuestrear_vuelta_en_malla_espacial(unica_fila).empty

    span_corto = pd.DataFrame(
        {
            "Time": _tiempos_segundos([0.0, 0.25]),
            "Distance": [0.0, 5.0],
            "Speed": [100.0, 100.0],
        }
    )
    assert remuestrear_vuelta_en_malla_espacial(span_corto).empty


def test_devuelve_vacio_sin_columnas_obligatorias():
    sin_distancia = pd.DataFrame({"Speed": [100.0, 110.0]})
    assert remuestrear_vuelta_en_malla_espacial(sin_distancia).empty


def test_retroceso_pequeno_en_distance_mantiene_tiempo_monotono():
    car_data = pd.DataFrame(
        {
            "Time": _tiempos_segundos([0.0, 0.25, 0.50, 0.75, 1.00]),
            "Distance": [0.0, 10.0, 9.5, 20.0, 30.0],
            "Speed": [144.0] * 5,
        }
    )

    telemetry = remuestrear_vuelta_en_malla_espacial(car_data)

    assert telemetry["Distance"].tolist() == [0.0, 10.0, 20.0, 30.0]
    assert telemetry["ElapsedTime"].is_monotonic_increasing
    assert telemetry["Time"].is_monotonic_increasing
    assert (telemetry["DeltaTime"] >= 0.0).all()


def test_merge_posicion_utc_vs_naive_y_date_sin_time():
    dates_utc = pd.date_range("2024-03-02 15:00:00", periods=5, freq="500ms", tz="UTC")
    dates_naive_us = (
        pd.date_range("2024-03-02 15:00:00", periods=5, freq="500ms")
        .to_series()
        .astype("datetime64[us]")
        .reset_index(drop=True)
    )
    distances = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
    car_data = pd.DataFrame(
        {
            "Date": dates_utc,
            "Distance": distances,
            "Speed": [72.0] * 5,
        }
    )
    position_data = pd.DataFrame(
        {
            "Date": dates_naive_us,
            "X": 2.0 * distances,
            "Y": -distances,
        }
    )

    telemetry = remuestrear_vuelta_en_malla_espacial(car_data, position_data)

    assert "Time" not in telemetry.columns
    assert "Date" in telemetry.columns
    assert telemetry["Date"].dt.tz is not None
    np.testing.assert_allclose(telemetry["X"].to_numpy(), 2.0 * distances)

    weather = pd.DataFrame(
        {
            "Time": _tiempos_segundos([0.0, 1.0, 2.0]),
            "AirTemp": [24.0, 24.5, 25.0],
        }
    )
    merged = unir_meteorologia_en_vuelta(telemetry, weather)
    assert len(merged) == len(telemetry)


def test_nan_aislados_en_continuas_y_brake_boolean_nullable():
    car_data = pd.DataFrame(
        {
            "Time": _tiempos_segundos([0.0, 0.5, 1.0, 1.5]),
            "Distance": [0.0, 10.0, 20.0, 30.0],
            "Speed": [100.0, 110.0, 120.0, 130.0],
            "Throttle": [0.0, np.nan, 100.0, 100.0],
            "Brake": pd.Series([pd.NA, True, False, False], dtype="boolean"),
        }
    )

    telemetry = remuestrear_vuelta_en_malla_espacial(car_data)

    assert not telemetry["Throttle"].isna().any()
    np.testing.assert_allclose(
        telemetry.loc[telemetry["Distance"] == 10.0, "Throttle"].iloc[0], 50.0
    )
    assert telemetry["Brake"].tolist() == [0, 1, 0, 0]
    assert str(telemetry["Brake"].dtype) == "int8"
