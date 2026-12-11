import numpy as np
import pandas as pd

from src.config import config
from src.data.cleaning import (
    normalizar_tipos_y_valores_faltantes,
    unir_meteorologia_en_vuelta,
)
from src.data.quality import marcar_calidad_telemetria_vuelta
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


def _vuelta_a_40_mps(n_packets: int = 31) -> pd.DataFrame:
    """Paquetes de /car_data cada 0.25 s a 144 km/h (10 m por paquete)."""
    times = np.arange(n_packets) * 0.25
    return pd.DataFrame(
        {
            "Time": _tiempos_segundos(times.tolist()),
            "Distance": 40.0 * times,
            "Speed": [144.0] * n_packets,
            "RPM": 11000.0 + 10.0 * np.arange(n_packets),
            "nGear": [7] * n_packets,
            "Throttle": [100.0] * n_packets,
        }
    )


def _location_desfasada(max_time: float = 7.6) -> pd.DataFrame:
    """/location a ~3.7 Hz desfasada de /car_data; X = Distance, Y = -Distance."""
    times = np.arange(0.1, max_time, 0.27)
    return pd.DataFrame(
        {"Time": _tiempos_segundos(times.tolist()), "X": 40 * times, "Y": -40 * times}
    )


def test_location_se_interpola_en_el_tiempo_sin_escalones_congelados():
    telemetry = remuestrear_vuelta_en_malla_espacial(
        _vuelta_a_40_mps(), _location_desfasada()
    )

    # Dentro del rango de /location (0.1 s - 7.39 s) no hay extrapolacion.
    covered = telemetry["Distance"].between(10.0, 290.0)
    np.testing.assert_allclose(
        telemetry.loc[covered, "X"], telemetry.loc[covered, "Distance"]
    )
    np.testing.assert_allclose(
        telemetry.loc[covered, "Y"], -telemetry.loc[covered, "Distance"]
    )
    assert telemetry["quality_position_stale"].sum() == 0
    assert telemetry["quality_car_data_frozen"].sum() == 0


def test_corte_de_location_a_mitad_de_vuelta_deja_xy_nan_y_marca_obsoleta():
    # Caso Monaco 2026: /location deja de emitir en t = 2.8 s (Distance 112 m).
    location = _location_desfasada()
    location = location[location["Time"] <= pd.Timedelta(seconds=3.0)]

    telemetry = remuestrear_vuelta_en_malla_espacial(_vuelta_a_40_mps(), location)

    # Hasta 1 s despues de la ultima posicion se conserva la mas cercana; despues NaN.
    after_cut = telemetry["Distance"] >= 160.0
    assert telemetry.loc[after_cut, ["X", "Y"]].isna().all().all()
    assert telemetry.loc[after_cut, "quality_position_stale"].eq(1).all()
    assert telemetry.loc[~after_cut, "quality_position_stale"].eq(0).all()
    assert str(telemetry["quality_position_stale"].dtype) == "int8"

    lap = telemetry.assign(**{config.train.target_column: 0.0})
    marcada = marcar_calidad_telemetria_vuelta(lap)
    # La posicion retenida (X congelada a 144 km/h) tambien es obsoleta.
    stale = marcada.set_index("Distance")["quality_position_stale"]
    assert stale.loc[130.0:].eq(1).all()
    assert stale.loc[:110.0].eq(0).all()

    normalized = normalizar_tipos_y_valores_faltantes(marcada)
    assert normalized.loc[after_cut, ["X", "Y"]].isna().all().all()
    assert not (normalized[["X", "Y"]] == 0.0).all(axis=1).any()


def test_hueco_de_location_mayor_de_1s_no_une_los_extremos():
    location = _location_desfasada()
    location = location[
        (location["Time"] <= pd.Timedelta(seconds=2.0))
        | (location["Time"] >= pd.Timedelta(seconds=3.5))
    ]

    telemetry = remuestrear_vuelta_en_malla_espacial(_vuelta_a_40_mps(), location)

    by_distance = telemetry.set_index("Distance")
    in_gap = by_distance.loc[80.0:140.0]
    assert in_gap[["X", "Y"]].isna().all().all()
    assert in_gap["quality_position_stale"].eq(1).all()
    outside = by_distance.drop(index=in_gap.index)
    assert outside["quality_position_stale"].eq(0).all()
    assert outside["X"].notna().all()


def test_car_data_congelado_racha_y_paquete_aislado_marcan_la_malla():
    car_data = _vuelta_a_40_mps()
    # Racha de 3 paquetes identicos (10, 11, 12) en Speed, RPM y nGear.
    car_data.loc[[11, 12], "RPM"] = car_data.loc[10, "RPM"]
    # Pico de un paquete con RPM duplicado: 144 -> 180 km/h en el paquete 20.
    car_data.loc[20, "Speed"] = 180.0
    car_data.loc[20, "RPM"] = car_data.loc[19, "RPM"]

    telemetry = remuestrear_vuelta_en_malla_espacial(car_data)

    flagged = telemetry.loc[telemetry["quality_car_data_frozen"] == 1, "Distance"]
    assert flagged.tolist() == [110.0, 120.0, 200.0]
    assert str(telemetry["quality_car_data_frozen"].dtype) == "int8"


def test_coche_parado_y_racha_corta_no_se_marcan_como_congelados():
    car_data = _vuelta_a_40_mps(n_packets=12)
    # Solo 2 paquetes identicos: por debajo de min_frozen_car_data_samples.
    car_data.loc[5, "RPM"] = car_data.loc[4, "RPM"]
    parado = pd.DataFrame(
        {
            "Time": _tiempos_segundos((3.0 + 0.25 * np.arange(1, 9)).tolist()),
            "Distance": [car_data["Distance"].iloc[-1]] * 8,
            "Speed": [0.0] * 8,
            "RPM": [4000.0] * 8,
            "nGear": [0] * 8,
            "Throttle": [0.0] * 8,
        }
    )

    telemetry = remuestrear_vuelta_en_malla_espacial(
        pd.concat([car_data, parado], ignore_index=True)
    )

    assert telemetry["quality_car_data_frozen"].eq(0).all()


def test_sin_rpm_ngear_ni_location_las_banderas_nuevas_degradan_a_cero():
    car_data, _ = _car_data_continua()
    car_data = car_data.drop(columns=["RPM"]).assign(
        X=car_data["Distance"], Y=car_data["Distance"]
    )

    telemetry = remuestrear_vuelta_en_malla_espacial(car_data)

    for column in ("quality_position_stale", "quality_car_data_frozen"):
        assert telemetry[column].eq(0).all()
        assert str(telemetry[column].dtype) == "int8"
    assert telemetry["X"].notna().all()
