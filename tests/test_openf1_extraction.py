import numpy as np
import pandas as pd
import pytest
import requests

from src.data.build_base_dataset import construir_datos_base_vuelta
from src.data.extraction import (
    anadir_metadatos_vuelta,
    construir_metadatos_vuelta_openf1,
    extraer_telemetria_piloto_openf1,
    extraer_telemetria_vuelta_openf1,
    integrar_distancia_telemetria,
    normalizar_meteorologia_openf1,
    obtener_intervalos_bandera_no_verde,
    seleccionar_vueltas_limpias_openf1,
)
from src.data.openf1_client import ClienteOpenF1, obtener_sesion_carrera
from src.data.spatial_grid import TELEMETRY_COLUMNS

SESSION_START = pd.Timestamp("2024-03-02T15:00:00Z")


class _RespuestaFalsa:
    def __init__(self, status_code: int, payload=None, headers=None):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}

    @property
    def ok(self) -> bool:
        return 200 <= self.status_code < 300

    def json(self):
        return self._payload

    def raise_for_status(self) -> None:
        if not self.ok:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class _SesionFalsa:
    """Sesion requests falsa: cero llamadas de red durante pytest."""

    def __init__(self, respuestas):
        self._respuestas = list(respuestas)
        self.llamadas = 0

    def get(self, url, params=None, timeout=None):
        self.llamadas += 1
        return self._respuestas.pop(0)


class _SesionPorEndpoint:
    """Sesion falsa que devuelve un payload segun el endpoint solicitado."""

    def __init__(self, payloads: dict[str, list[dict]]):
        self._payloads = payloads
        self.llamadas = 0

    def get(self, url, params=None, timeout=None):
        self.llamadas += 1
        for endpoint, payload in self._payloads.items():
            if url.endswith(endpoint):
                return _RespuestaFalsa(200, payload)
        return _RespuestaFalsa(404, None)


def _records_coche(times: list[float]) -> list[dict]:
    records = []
    for index, segundo in enumerate(times):
        records.append(
            {
                "date": (SESSION_START + pd.Timedelta(seconds=segundo)).isoformat(),
                "speed": 72.0,
                "rpm": 9000.0,
                "throttle": 100.0,
                "brake": 100 if index == 2 else 0,
                "drs": 8 if index == 1 else 0,
                "n_gear": 5,
            }
        )
    return records


def _records_posicion(times: list[float]) -> list[dict]:
    return [
        {
            "date": (SESSION_START + pd.Timedelta(seconds=segundo)).isoformat(),
            "x": 1500,
            "y": 2500,
        }
        for segundo in times
    ]


def test_cache_disco_evita_la_segunda_peticion(tmp_path):
    sesion = _SesionFalsa([_RespuestaFalsa(200, [{"session_key": 1}])])
    cliente = ClienteOpenF1(
        cache_dir=tmp_path, min_interval_seconds=0.0, session=sesion
    )

    primera = cliente.obtener("/sessions", {"year": 2024})
    segunda = cliente.obtener("/sessions", {"year": 2024})

    assert primera == segunda == [{"session_key": 1}]
    assert sesion.llamadas == 1


def test_respuesta_404_devuelve_lista_vacia(tmp_path):
    sesion = _SesionFalsa([_RespuestaFalsa(404)])
    cliente = ClienteOpenF1(
        cache_dir=tmp_path, min_interval_seconds=0.0, session=sesion
    )

    assert cliente.obtener("/car_data", {"session_key": 1}) == []
    assert sesion.llamadas == 1


def test_429_reintenta_y_devuelve_datos(tmp_path, monkeypatch):
    monkeypatch.setattr("src.data.openf1_client.time.sleep", lambda _: None)
    sesion = _SesionFalsa(
        [
            _RespuestaFalsa(429, headers={"Retry-After": "0"}),
            _RespuestaFalsa(200, [{"ok": True}]),
        ]
    )
    cliente = ClienteOpenF1(
        cache_dir=tmp_path, min_interval_seconds=0.0, session=sesion, max_retries=3
    )

    assert cliente.obtener("/sessions", {"year": 2024}) == [{"ok": True}]
    assert sesion.llamadas == 2


def test_obtener_sesion_carrera_distingue_circuitos(tmp_path):
    sesiones = [
        {
            "session_key": 1,
            "circuit_short_name": "Miami",
            "country_name": "United States",
            "location": "Miami",
        },
        {
            "session_key": 2,
            "circuit_short_name": "Austin",
            "country_name": "United States",
            "location": "Austin",
        },
        {
            "session_key": 3,
            "circuit_short_name": "Las Vegas",
            "country_name": "United States",
            "location": "Las Vegas",
        },
        {
            "session_key": 4,
            "circuit_short_name": "Catalunya",
            "country_name": "Spain",
            "location": "Montmelo",
        },
        {
            "session_key": 5,
            "circuit_short_name": "Madring",
            "country_name": "Spain",
            "location": "Madrid",
        },
        {
            "session_key": 6,
            "circuit_short_name": "Sakhir",
            "country_name": "Bahrain",
            "location": "Sakhir",
        },
        {
            "session_key": 7,
            "circuit_short_name": "Kuala Lumpur",
            "country_name": "Malaysia",
            "location": "Sepang",
        },
    ]
    sesion = _SesionFalsa([_RespuestaFalsa(200, sesiones)])
    cliente = ClienteOpenF1(
        cache_dir=tmp_path, min_interval_seconds=0.0, session=sesion
    )

    assert obtener_sesion_carrera(cliente, 2024, "Miami")["session_key"] == 1
    assert obtener_sesion_carrera(cliente, 2024, "United States")["session_key"] == 2
    assert obtener_sesion_carrera(cliente, 2024, "Las Vegas")["session_key"] == 3
    assert obtener_sesion_carrera(cliente, 2024, "Spain")["session_key"] == 4
    assert obtener_sesion_carrera(cliente, 2024, "Madrid")["session_key"] == 5
    assert obtener_sesion_carrera(cliente, 2024, "Bahrain")["session_key"] == 6


def _vuelta(numero, inicio_segundos, duracion=90.0, **extra):
    vuelta = {
        "lap_number": numero,
        "date_start": (
            SESSION_START + pd.Timedelta(seconds=inicio_segundos)
        ).isoformat(),
        "lap_duration": duracion,
        "duration_sector_1": duracion / 3,
        "duration_sector_2": duracion / 3,
        "duration_sector_3": duracion / 3,
    }
    vuelta.update(extra)
    return vuelta


def test_seleccionar_vueltas_limpias_descarta_pit_y_banderas():
    intervalos = [
        (
            SESSION_START + pd.Timedelta(seconds=300),
            SESSION_START + pd.Timedelta(seconds=360),
        ),
        (
            SESSION_START + pd.Timedelta(seconds=600),
            SESSION_START + pd.Timedelta(seconds=630),
        ),
        (
            SESSION_START + pd.Timedelta(seconds=900),
            SESSION_START + pd.Timedelta(seconds=960),
        ),
    ]
    laps = [
        _vuelta(2, 0),
        _vuelta(3, 100, is_pit_out_lap=True),
        _vuelta(5, 180),
        _vuelta(6, 220, duration_sector_2=None),
        _vuelta(7, 240, lap_duration=None),
        _vuelta(8, 320),
        _vuelta(9, 610),
        _vuelta(10, 910),
        _vuelta(0, 950),
    ]

    limpias = seleccionar_vueltas_limpias_openf1(laps, {5}, intervalos)

    assert [int(vuelta["lap_number"]) for vuelta in limpias] == [2]


def test_integrar_distancia_telemetria_integra_trapecios():
    car_data = pd.DataFrame(
        {
            "Date": pd.date_range("2024-03-02T15:00:00", periods=4, freq="1s"),
            "Speed": [36.0, 36.0, 36.0, 36.0],
        }
    )

    integrada = integrar_distancia_telemetria(car_data)

    np.testing.assert_allclose(
        integrada["Distance"].to_numpy(), [0.0, 10.0, 20.0, 30.0]
    )


def test_intervalos_bandera_no_verde_safety_car_y_amarilla():
    race_control = [
        {
            "date": (SESSION_START + pd.Timedelta(seconds=10)).isoformat(),
            "message": "SAFETY CAR DEPLOYED",
            "flag": None,
        },
        {
            "date": (SESSION_START + pd.Timedelta(seconds=40)).isoformat(),
            "message": "SAFETY CAR IN THIS LAP",
            "flag": None,
        },
        {
            "date": (SESSION_START + pd.Timedelta(seconds=65)).isoformat(),
            "message": "TRACK CLEAR",
            "flag": "CLEAR",
            "scope": "Track",
        },
        {
            "date": (SESSION_START + pd.Timedelta(seconds=80)).isoformat(),
            "message": "YELLOW IN TRACK SECTOR 2",
            "flag": "YELLOW",
            "scope": "Sector",
            "sector": 2,
        },
        {
            "date": (SESSION_START + pd.Timedelta(seconds=95)).isoformat(),
            "message": "CLEAR IN TRACK SECTOR 2",
            "flag": "CLEAR",
            "scope": "Sector",
            "sector": 2,
        },
    ]

    intervalos = obtener_intervalos_bandera_no_verde(
        race_control, SESSION_START + pd.Timedelta(seconds=120)
    )

    assert intervalos == [
        (
            SESSION_START + pd.Timedelta(seconds=10),
            SESSION_START + pd.Timedelta(seconds=65),
        ),
        (
            SESSION_START + pd.Timedelta(seconds=80),
            SESSION_START + pd.Timedelta(seconds=95),
        ),
    ]


def test_extraer_telemetria_vuelta_openf1_conserva_esquema_y_calidad():
    times = [0.0, 0.25, 0.5, 0.75, 1.0, 2.0, 2.25, 2.5, 2.75, 3.0]
    car_records = _records_coche(times)
    pos_records = _records_posicion(times)

    telemetry = extraer_telemetria_vuelta_openf1(
        car_records, pos_records, SESSION_START
    )

    assert telemetry["Distance"].tolist() == [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    assert telemetry.loc[telemetry["Distance"] == 10.0, "Brake"].iloc[0] == 1
    assert telemetry["Brake"].dtype == np.int8
    assert telemetry["DRS"].dtype == np.int16
    assert (telemetry["X"] == 1500).all()
    assert (telemetry["Y"] == 2500).all()
    assert telemetry["quality_raw_gap"].sum() > 0
    assert pd.api.types.is_timedelta64_dtype(telemetry["Time"])

    weather = pd.DataFrame(
        {
            "Time": pd.to_timedelta([0.0, 10.0], unit="s"),
            "AirTemp": [25.0, 26.0],
        }
    )
    from src.data.cleaning import unir_meteorologia_en_vuelta

    merged = unir_meteorologia_en_vuelta(telemetry, weather)
    assert merged["AirTemp"].notna().all()


def _tablas_sinteticas() -> tuple[dict, dict, dict[str, list[dict]]]:
    inicio_vuelta = SESSION_START + pd.Timedelta(seconds=300)
    session = {
        "session_key": 99,
        "date_start": SESSION_START.isoformat(),
        "date_end": (SESSION_START + pd.Timedelta(seconds=900)).isoformat(),
    }
    lap = {
        "lap_number": 2,
        "driver_number": 1,
        "date_start": inicio_vuelta.isoformat(),
        "lap_duration": 60.0,
        "duration_sector_1": 20.0,
        "duration_sector_2": 20.0,
        "duration_sector_3": 20.0,
        "is_pit_out_lap": False,
    }
    tablas = {
        "laps": [lap],
        "stints": [
            {
                "driver_number": 1,
                "stint_number": 1,
                "lap_start": 1,
                "lap_end": 30,
                "compound": "MEDIUM",
                "tyre_age_at_start": 2,
            }
        ],
        "pit": [],
        "weather": [
            {
                "date": (SESSION_START + pd.Timedelta(seconds=segundo)).isoformat(),
                "air_temperature": 24.0,
                "humidity": 50.0,
                "pressure": 1010.0,
                "rainfall": 0,
                "track_temperature": 30.0,
                "wind_direction": 180.0,
                "wind_speed": 2.0,
            }
            for segundo in range(0, 901, 30)
        ],
        "race_control": [],
    }

    muestras = np.arange(0.0, 60.0, 0.1)
    car_records = [
        {
            "date": (inicio_vuelta + pd.Timedelta(seconds=segundo)).isoformat(),
            "speed": 180.0,
            "rpm": 11000.0,
            "throttle": 95.0,
            "brake": 0,
            "drs": 12,
            "n_gear": 7,
        }
        for segundo in muestras
    ]
    pos_records = [
        {
            "date": (inicio_vuelta + pd.Timedelta(seconds=segundo)).isoformat(),
            "x": 1000 + int(indice * 10),
            "y": 2000 - int(indice * 5),
        }
        for indice, segundo in enumerate(muestras)
    ]
    payloads = {"/car_data": car_records, "/location": pos_records}
    return session, tablas, payloads


def test_flujo_completo_piloto_construye_dataset_base(tmp_path):
    session, tablas, payloads = _tablas_sinteticas()
    cliente = ClienteOpenF1(
        cache_dir=tmp_path,
        min_interval_seconds=0.0,
        session=_SesionPorEndpoint(payloads),
    )

    datos, missing = extraer_telemetria_piloto_openf1(
        cliente, session, tablas, 2024, "Bahrain", "VER", "Red Bull", 1
    )

    assert not datos.empty
    assert missing == {}
    assert set(TELEMETRY_COLUMNS).issubset(datos.columns)
    assert datos["LapNumber"].unique().tolist() == [2]
    assert datos["Compound"].iloc[0] == "MEDIUM"
    assert datos["FreshTyre"].iloc[0] == np.False_

    base = construir_datos_base_vuelta(datos)
    residuo = base["y_speed_residual_mps"].dropna()
    assert len(residuo) > 0
    assert np.isfinite(residuo.to_numpy()).all()


def test_metadatos_vuelta_openf1_calculan_tyre_life_y_fresh_tyre():
    metadata = construir_metadatos_vuelta_openf1(
        {"lap_number": 7},
        [
            {
                "stint_number": 2,
                "lap_start": 5,
                "lap_end": 20,
                "compound": "SOFT",
                "tyre_age_at_start": 4,
            }
        ],
        2024,
        "Bahrain",
        "VER",
        "Red Bull",
    )

    assert metadata["Stint"] == 2.0
    assert metadata["Compound"] == "SOFT"
    assert metadata["TyreLife"] == 6.0
    assert metadata["FreshTyre"] is False
    assert metadata["LapUID"] == "2024_Bahrain_VER_lap_7"


def test_normalizar_meteorologia_y_anadir_metadatos_compatibles():
    weather = normalizar_meteorologia_openf1(
        [
            {
                "date": (SESSION_START + pd.Timedelta(seconds=5)).isoformat(),
                "air_temperature": 22.0,
                "humidity": 45.0,
                "pressure": 1005.0,
                "rainfall": 1,
                "track_temperature": 28.0,
                "wind_direction": 90.0,
                "wind_speed": 3.0,
            }
        ],
        SESSION_START,
    )

    assert weather.loc[0, "Time"] == pd.Timedelta(seconds=5)
    assert weather.loc[0, "AirTemp"] == 22.0
    assert bool(weather.loc[0, "Rainfall"]) is True

    telemetry = pd.DataFrame(
        {
            "Time": pd.to_timedelta([0.0, 1.0], unit="s"),
            "Speed": [10.0, 11.0],
        }
    )
    con_metadatos = anadir_metadatos_vuelta(telemetry, {"Year": 2024})
    assert con_metadatos["Year"].tolist() == [2024, 2024]
    assert con_metadatos["SampleInLap"].tolist() == [0, 1]


def test_stints_se_filtran_por_piloto_en_extraccion(tmp_path):
    session, tablas, payloads = _tablas_sinteticas()
    # Ponemos primero otro piloto (#44) con compuesto distinto en la misma vuelta 2.
    tablas["stints"] = [
        {
            "driver_number": 44,
            "stint_number": 1,
            "lap_start": 1,
            "lap_end": 25,
            "compound": "HARD",
            "tyre_age_at_start": 0,
        },
        *tablas["stints"],
    ]
    cliente = ClienteOpenF1(
        cache_dir=tmp_path,
        min_interval_seconds=0.0,
        session=_SesionPorEndpoint(payloads),
    )

    datos, _ = extraer_telemetria_piloto_openf1(
        cliente, session, tablas, 2024, "Bahrain", "VER", "Red Bull", 1
    )

    assert datos["Compound"].iloc[0] == "MEDIUM"
    assert datos["TyreLife"].iloc[0] == 3.0


def test_vsc_2026_roja_track_clear_sc_repetido_y_amarillas_por_sector():
    race_control = [
        {
            "date": (SESSION_START + pd.Timedelta(seconds=10)).isoformat(),
            "message": "VSC DEPLOYED",
            "flag": None,
        },
        {
            "date": (SESSION_START + pd.Timedelta(seconds=45)).isoformat(),
            "message": "VSC ENDING",
            "flag": None,
        },
        {
            "date": (SESSION_START + pd.Timedelta(seconds=100)).isoformat(),
            "message": "SAFETY CAR DEPLOYED",
            "flag": None,
        },
        {
            "date": (SESSION_START + pd.Timedelta(seconds=130)).isoformat(),
            "message": "RED FLAG",
            "flag": "RED",
            "scope": "Track",
        },
        {
            "date": (SESSION_START + pd.Timedelta(seconds=200)).isoformat(),
            "message": "SAFETY CAR DEPLOYED",
            "flag": None,
        },
        {
            "date": (SESSION_START + pd.Timedelta(seconds=260)).isoformat(),
            "message": "TRACK CLEAR",
            "flag": "CLEAR",
            "scope": "Track",
        },
        {
            "date": (SESSION_START + pd.Timedelta(seconds=300)).isoformat(),
            "message": "DOUBLE YELLOW IN TRACK SECTOR 7",
            "flag": "DOUBLE YELLOW",
            "scope": "Sector",
            "sector": 7,
        },
        {
            "date": (SESSION_START + pd.Timedelta(seconds=310)).isoformat(),
            "message": "YELLOW IN TRACK SECTOR 6",
            "flag": "YELLOW",
            "scope": "Sector",
            "sector": 6,
        },
        {
            "date": (SESSION_START + pd.Timedelta(seconds=320)).isoformat(),
            "message": "CLEAR IN TRACK SECTOR 6",
            "flag": "CLEAR",
            "scope": "Sector",
            "sector": 6,
        },
        {
            "date": (SESSION_START + pd.Timedelta(seconds=350)).isoformat(),
            "message": "CLEAR IN TRACK SECTOR 7",
            "flag": "CLEAR",
            "scope": "Sector",
            "sector": 7,
        },
    ]

    intervalos = obtener_intervalos_bandera_no_verde(
        race_control, SESSION_START + pd.Timedelta(seconds=400)
    )

    assert (
        SESSION_START + pd.Timedelta(seconds=10),
        SESSION_START + pd.Timedelta(seconds=45),
    ) in intervalos
    # El SC abierto en 100 s no fue machacado por el mensaje en 200 s.
    assert (
        SESSION_START + pd.Timedelta(seconds=100),
        SESSION_START + pd.Timedelta(seconds=260),
    ) in intervalos
    # La roja se cerro con TRACK CLEAR sin necesitar GREEN.
    assert (
        SESSION_START + pd.Timedelta(seconds=130),
        SESSION_START + pd.Timedelta(seconds=260),
    ) in intervalos
    # El CLEAR del sector 6 no cerro la amarilla del sector 7.
    assert (
        SESSION_START + pd.Timedelta(seconds=300),
        SESSION_START + pd.Timedelta(seconds=350),
    ) in intervalos
    assert (
        SESSION_START + pd.Timedelta(seconds=310),
        SESSION_START + pd.Timedelta(seconds=320),
    ) in intervalos


def test_sesion_que_acaba_despues_de_date_end_conserva_intervalos(tmp_path):
    session, tablas, payloads = _tablas_sinteticas()
    # date_end programado antes de que termine la vuelta real (caso bandera roja).
    session["date_end"] = (SESSION_START + pd.Timedelta(seconds=200)).isoformat()
    tablas["race_control"] = [
        {
            "date": (SESSION_START + pd.Timedelta(seconds=310)).isoformat(),
            "message": "SAFETY CAR DEPLOYED",
            "flag": None,
        }
    ]
    cliente = ClienteOpenF1(
        cache_dir=tmp_path,
        min_interval_seconds=0.0,
        session=_SesionPorEndpoint(payloads),
    )

    datos, _ = extraer_telemetria_piloto_openf1(
        cliente, session, tablas, 2024, "Bahrain", "VER", "Red Bull", 1
    )

    assert datos.empty


def test_integrar_distancia_aplica_offset_inicial_y_soporta_speed_nan():
    lap_start = pd.Timestamp("2024-03-02T15:00:00Z")
    car_data = pd.DataFrame(
        {
            "Date": pd.to_datetime(
                [
                    "2024-03-02T15:00:00.5",
                    "2024-03-02T15:00:01.5",
                    "2024-03-02T15:00:02.5",
                ]
            ),
            "Speed": [72.0, np.nan, 72.0],
        }
    )

    integrada = integrar_distancia_telemetria(car_data, lap_start=lap_start)

    # 72 km/h = 20 m/s -> 0.5 s de offset inicial = 10 m; luego +20 m/s cada segundo.
    np.testing.assert_allclose(integrada["Distance"].to_numpy(), [10.0, 30.0, 50.0])


def test_cliente_openf1_rechaza_parametros_nulos_y_recupera_cache_corrupta(tmp_path):
    sesion = _SesionFalsa([_RespuestaFalsa(200, [{"ok": 1}])])
    cliente = ClienteOpenF1(
        cache_dir=tmp_path, min_interval_seconds=0.0, session=sesion
    )

    with pytest.raises(ValueError):
        cliente.obtener("/laps", {"session_key": None})

    cache_path = cliente._ruta_cache("/sessions", {"year": 2024})
    cache_path.write_text("{json corrupto", encoding="utf-8")

    assert cliente.obtener("/sessions", {"year": 2024}) == [{"ok": 1}]
    assert sesion.llamadas == 1
