"""Fase 1: extrae telemetria limpia en malla espacial (10 m) desde OpenF1."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from src.config import config
from src.data._summary import escribir_resumen
from src.data.cleaning import WEATHER_COLUMNS, unir_meteorologia_en_vuelta
from src.data.openf1_client import ClienteOpenF1, obtener_sesion_carrera
from src.data.spatial_grid import (
    TELEMETRY_COLUMNS,
    remuestrear_vuelta_en_malla_espacial,
)
from src.utils import (
    asegurar_directorios,
    construir_identificador_vuelta,
    crear_nombre_seguro,
    imprimir_fase,
)

OUTPUT_COLUMNS = [
    *TELEMETRY_COLUMNS,
    *WEATHER_COLUMNS[1:],
    "Year",
    "GP",
    "Driver",
    "Team",
    "Stint",
    "Compound",
    "TyreLife",
    "FreshTyre",
    "LapNumber",
    "LapUID",
]

_TIPOS_SALIDA = {
    "Brake": "int8",
    "nGear": "int8",
    "quality_raw_gap": "int8",
    "quality_position_stale": "int8",
    "quality_car_data_frozen": "int8",
    "DRS": "int16",
    "SampleInLap": "int32",
    "Year": "int64",
    "LapNumber": "int64",
}

_COLUMNAS_METEO_OPENF1 = {
    "air_temperature": "AirTemp",
    "humidity": "Humidity",
    "pressure": "Pressure",
    "rainfall": "Rainfall",
    "track_temperature": "TrackTemp",
    "wind_direction": "WindDirection",
    "wind_speed": "WindSpeed",
}

_RE_VSC_DEPLOYED = re.compile(r"\b(?:VIRTUAL SAFETY CAR|VSC)\s+DEPLOYED\b")
_RE_VSC_ENDING = re.compile(r"\b(?:VIRTUAL SAFETY CAR|VSC)\s+ENDING\b")
_RE_SC_DEPLOYED = re.compile(r"\bSAFETY CAR\s+DEPLOYED\b")
_YELLOW_FLAGS = {"YELLOW", "DOUBLE YELLOW"}
_YELLOW_MAX_WINDOW_SECONDS = 30.0
_RED_RESTART_BUFFER_SECONDS = 15.0


def _fecha_utc(valor: Any) -> pd.Timestamp:
    """Convierte un valor a Timestamp UTC (o NaT si no es parseable)."""
    return pd.to_datetime(valor, utc=True, errors="coerce", format="ISO8601")


def _fechas_utc_naive(valores: Any) -> Any:
    """Convierte fechas a UTC naive para respetar el esquema Parquet."""
    fechas = pd.to_datetime(valores, utc=True, errors="coerce", format="ISO8601")
    if isinstance(fechas, pd.Series):
        return fechas.dt.tz_localize(None)
    return fechas.tz_localize(None) if pd.notna(fechas) else pd.NaT


def _numero(valor: Any) -> float | None:
    """Convierte un valor a float finito o None."""
    numero = pd.to_numeric(valor, errors="coerce")
    if pd.isna(numero) or not np.isfinite(numero):
        return None
    return float(numero)


def _filtrar_por_piloto(
    registros: list[dict[str, Any]], driver_number: int
) -> list[dict[str, Any]]:
    """Conserva solo los registros que pertenecen a `driver_number`."""
    objetivo = float(driver_number)
    return [r for r in registros if _numero(r.get("driver_number")) == objetivo]


def _calcular_ventana_vuelta(
    lap: dict[str, Any],
) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """Devuelve `(inicio_utc, fin_utc)` de una vuelta o `None` si falta informacion."""
    inicio = _fecha_utc(lap.get("date_start"))
    duracion = _numero(lap.get("lap_duration"))
    if pd.isna(inicio) or duracion is None or duracion <= 0:
        return None
    return inicio, inicio + pd.to_timedelta(duracion, unit="s")


def _registros_ordenados_por_fecha(
    registros: list[dict[str, Any]],
) -> list[tuple[pd.Timestamp, dict[str, Any]]]:
    pares = [
        (instante, registro)
        for registro in registros
        if pd.notna(instante := _fecha_utc(registro.get("date")))
    ]
    return sorted(pares, key=lambda par: par[0])


def obtener_intervalos_bandera_no_verde(
    race_control: list[dict[str, Any]], session_end: pd.Timestamp
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Devuelve los intervalos con pista neutralizada (SC, VSC, roja y amarillas)."""
    fin_sesion = _fecha_utc(session_end)
    mensajes = _registros_ordenados_por_fecha(race_control)

    abiertos: dict[str, pd.Timestamp | None] = {
        "SAFETY_CAR": None,
        "VIRTUAL_SAFETY_CAR": None,
        "RED": None,
    }
    amarillas_por_sector: dict[Any, pd.Timestamp] = {}
    intervalos: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    def registrar(inicio: pd.Timestamp | None, fin: pd.Timestamp) -> None:
        if inicio is not None and pd.notna(fin) and fin >= inicio:
            intervalos.append((inicio, fin))

    def cerrar(tipo: str, fin: pd.Timestamp) -> None:
        registrar(abiertos[tipo], fin)
        abiertos[tipo] = None

    for instante, registro in mensajes:
        mensaje = str(registro.get("message") or "").upper()
        bandera = str(registro.get("flag") or "").upper()
        alcance = str(registro.get("scope") or "").upper()
        sector = registro.get("sector")
        es_track_clear = bandera == "CLEAR" and alcance == "TRACK"
        es_verde = bandera == "GREEN"

        # Aperturas (solo si el tipo no esta ya abierto, para no machacar el inicio).
        if _RE_VSC_DEPLOYED.search(mensaje):
            if abiertos["VIRTUAL_SAFETY_CAR"] is None:
                abiertos["VIRTUAL_SAFETY_CAR"] = instante
        elif _RE_SC_DEPLOYED.search(mensaje):
            if abiertos["SAFETY_CAR"] is None:
                abiertos["SAFETY_CAR"] = instante

        if bandera == "RED" and abiertos["RED"] is None:
            abiertos["RED"] = instante

        if bandera in _YELLOW_FLAGS and sector not in amarillas_por_sector:
            amarillas_por_sector[sector] = instante

        # Cierres.
        if _RE_VSC_ENDING.search(mensaje) or es_verde or es_track_clear:
            cerrar("VIRTUAL_SAFETY_CAR", instante)
        if es_track_clear or es_verde:
            cerrar("SAFETY_CAR", instante)
        if es_verde or es_track_clear:
            cerrar("RED", instante)
        elif "SESSION STARTED" in mensaje and abiertos["RED"] is not None:
            fin_roja = instante + pd.to_timedelta(_RED_RESTART_BUFFER_SECONDS, unit="s")
            cerrar(
                "RED", min(fin_roja, fin_sesion) if pd.notna(fin_sesion) else fin_roja
            )

        if es_verde or es_track_clear or (bandera == "CLEAR" and sector is None):
            for inicio_sector in amarillas_por_sector.values():
                registrar(inicio_sector, instante)
            amarillas_por_sector.clear()
        elif bandera == "CLEAR" and sector in amarillas_por_sector:
            registrar(amarillas_por_sector.pop(sector), instante)

    for tipo in abiertos:
        cerrar(tipo, fin_sesion)

    for inicio_amarillo in amarillas_por_sector.values():
        fin_ventana = inicio_amarillo + pd.to_timedelta(
            _YELLOW_MAX_WINDOW_SECONDS, unit="s"
        )
        fin_real = min(fin_ventana, fin_sesion) if pd.notna(fin_sesion) else fin_ventana
        registrar(inicio_amarillo, fin_real)

    return sorted(intervalos, key=lambda intervalo: intervalo[0])


def _lap_solapa_intervalo(
    inicio: pd.Timestamp,
    fin: pd.Timestamp,
    intervalos: list[tuple[pd.Timestamp, pd.Timestamp]],
) -> bool:
    return any(inicio <= alto and fin >= bajo for bajo, alto in intervalos)


def seleccionar_vueltas_limpias_openf1(
    laps: list[dict[str, Any]],
    pit_laps: set[int],
    non_green_intervals: list[tuple[pd.Timestamp, pd.Timestamp]],
) -> list[dict[str, Any]]:
    """Filtra las vueltas comparables de un piloto en una sesion de OpenF1."""
    seleccionadas: list[dict[str, Any]] = []

    for lap in laps:
        numero = _numero(lap.get("lap_number"))
        if numero is None or int(numero) <= 0:
            continue
        lap_number = int(numero)

        ventana = _calcular_ventana_vuelta(lap)
        if ventana is None:
            continue

        if any(_numero(lap.get(f"duration_sector_{i}")) is None for i in (1, 2, 3)):
            continue
        if bool(lap.get("is_pit_out_lap")) or lap_number in pit_laps:
            continue
        if _lap_solapa_intervalo(ventana[0], ventana[1], non_green_intervals):
            continue

        seleccionadas.append(lap)

    seleccionadas.sort(key=lambda lap: int(_numero(lap["lap_number"]) or 0))
    if (
        config.extract.use_small_sample
        and config.extract.max_laps_per_driver is not None
    ):
        return seleccionadas[: config.extract.max_laps_per_driver]
    return seleccionadas


def integrar_distancia_telemetria(
    car_df: pd.DataFrame, lap_start: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Integra la velocidad por trapecios para anadir `Distance` a la telemetria."""
    ordenado = car_df.sort_values("Date", kind="mergesort").reset_index(drop=True)
    delta_tiempo = (
        ordenado["Date"].diff().dt.total_seconds().fillna(0.0).clip(lower=0.0)
    )
    velocidad_mps = (
        pd.to_numeric(ordenado["Speed"], errors="coerce").interpolate().bfill().ffill()
        / 3.6
    ).fillna(0.0)
    velocidad_previa = velocidad_mps.shift(1).fillna(velocidad_mps)
    paso_distancia = 0.5 * (velocidad_mps + velocidad_previa) * delta_tiempo

    offset_inicial = 0.0
    if lap_start is not None and not ordenado.empty:
        inicio_vuelta = _fechas_utc_naive(lap_start)
        primer_sample = ordenado["Date"].iloc[0]
        if pd.notna(inicio_vuelta) and pd.notna(primer_sample):
            dt_inicial = (primer_sample - inicio_vuelta).total_seconds()
            if dt_inicial > 0:
                offset_inicial = float(velocidad_mps.iloc[0]) * dt_inicial

    ordenado["Distance"] = offset_inicial + paso_distancia.cumsum()
    return ordenado


def normalizar_meteorologia_openf1(
    weather_records: list[dict[str, Any]], session_start: pd.Timestamp
) -> pd.DataFrame:
    """Convierte `/weather` de OpenF1 al esquema que espera el merge meteorologico."""
    if not weather_records:
        return pd.DataFrame(columns=WEATHER_COLUMNS)

    original = pd.DataFrame(weather_records)
    inicio = _fecha_utc(session_start)
    datos: dict[str, Any] = {"Time": _fecha_utc(original["date"]) - inicio}
    for origen, destino in _COLUMNAS_METEO_OPENF1.items():
        datos[destino] = (
            pd.to_numeric(original[origen], errors="coerce")
            if origen in original.columns
            else pd.Series(np.nan, index=original.index)
        )

    normalizada = pd.DataFrame(datos).dropna(subset=["Time"])
    normalizada["Rainfall"] = normalizada["Rainfall"].fillna(0).astype(bool)
    return normalizada[WEATHER_COLUMNS].reset_index(drop=True)


def _buscar_stint(
    stints: list[dict[str, Any]], lap_number: int
) -> dict[str, Any] | None:
    for stint in stints:
        inicio = _numero(stint.get("lap_start"))
        fin = _numero(stint.get("lap_end"))
        if (
            inicio is not None
            and inicio <= lap_number
            and (fin is None or lap_number <= fin)
        ):
            return stint
    return None


def construir_metadatos_vuelta_openf1(
    lap: dict[str, Any],
    stints: list[dict[str, Any]],
    year: int,
    grand_prix: str,
    driver: str,
    team: str | None,
) -> dict[str, object]:
    """Construye los metadatos de vuelta a partir de lap y stints del piloto."""
    lap_number = int(_numero(lap.get("lap_number")) or 0)
    stint = _buscar_stint(stints, lap_number)
    stint_number: float | None = None
    compound: str | None = None
    tyre_life: float | None = None
    fresh_tyre = False

    if stint is not None:
        stint_number = _numero(stint.get("stint_number"))
        compound = stint.get("compound")
        edad_inicial = _numero(stint.get("tyre_age_at_start"))
        inicio_stint = _numero(stint.get("lap_start")) or lap_number
        if edad_inicial is not None:
            tyre_life = edad_inicial + (lap_number - inicio_stint)
            fresh_tyre = edad_inicial == 0

    return {
        "Year": int(year),
        "GP": grand_prix,
        "Driver": driver,
        "Team": team,
        "Stint": stint_number,
        "Compound": compound,
        "TyreLife": tyre_life,
        "FreshTyre": fresh_tyre,
        "LapNumber": lap_number,
        "LapUID": construir_identificador_vuelta(year, grand_prix, driver, lap_number),
    }


def anadir_metadatos_vuelta(
    lap_data: pd.DataFrame, metadata: dict[str, object]
) -> pd.DataFrame:
    """Anade los metadatos de vuelta a cada fila de telemetria."""
    lap_with_metadata = lap_data.assign(**metadata)
    if "SampleInLap" not in lap_with_metadata.columns:
        lap_with_metadata["SampleInLap"] = range(len(lap_with_metadata))
    return lap_with_metadata


def _preparar_car_data(
    car_records: list[dict[str, Any]] | pd.DataFrame, inicio: pd.Timestamp
) -> pd.DataFrame:
    """Normaliza `/car_data` de OpenF1 al esquema nativo usado por la malla."""
    if isinstance(car_records, pd.DataFrame) and "Date" in car_records.columns:
        if pd.api.types.is_datetime64_any_dtype(car_records["Date"]):
            return car_records.copy()

    car_data = pd.DataFrame(car_records)
    if car_data.empty:
        return car_data

    car_data = car_data.rename(
        columns={
            "date": "Date",
            "speed": "Speed",
            "rpm": "RPM",
            "throttle": "Throttle",
            "drs": "DRS",
            "n_gear": "nGear",
        }
    )
    car_data["Brake"] = (
        pd.to_numeric(car_data.get("brake"), errors="coerce").fillna(0) > 0
    ).astype("int8")
    car_data["Date"] = _fechas_utc_naive(car_data["Date"])
    car_data = car_data.dropna(subset=["Date"]).reset_index(drop=True)
    car_data["Time"] = car_data["Date"] - inicio
    for columna in ("Speed", "RPM", "Throttle", "DRS", "nGear"):
        if columna in car_data.columns:
            car_data[columna] = pd.to_numeric(car_data[columna], errors="coerce")
    return car_data


def _preparar_posicion(
    pos_records: list[dict[str, Any]] | pd.DataFrame, inicio: pd.Timestamp
) -> pd.DataFrame:
    """Normaliza `/location` de OpenF1 manteniendo X, Y en decimetros."""
    if isinstance(pos_records, pd.DataFrame) and "Date" in pos_records.columns:
        if pd.api.types.is_datetime64_any_dtype(pos_records["Date"]):
            return pos_records.copy()

    pos_data = pd.DataFrame(pos_records)
    if pos_data.empty:
        return pos_data

    pos_data = pos_data.rename(columns={"date": "Date", "x": "X", "y": "Y"})
    pos_data["Date"] = _fechas_utc_naive(pos_data["Date"])
    pos_data = pos_data.dropna(subset=["Date"]).reset_index(drop=True)
    pos_data["Time"] = pos_data["Date"] - inicio
    for columna in ("X", "Y"):
        pos_data[columna] = pd.to_numeric(pos_data[columna], errors="coerce")
    return pos_data


def extraer_telemetria_vuelta_openf1(
    lap_car_data: list[dict[str, Any]] | pd.DataFrame,
    lap_pos_data: list[dict[str, Any]] | pd.DataFrame,
    session_start: pd.Timestamp,
    lap_start: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Extrae la telemetria de una vuelta remuestreada en malla espacial."""
    inicio = _fechas_utc_naive(session_start)
    car_data = _preparar_car_data(lap_car_data, inicio)
    pos_data = _preparar_posicion(lap_pos_data, inicio)
    if car_data.empty:
        return pd.DataFrame()

    car_data = integrar_distancia_telemetria(car_data, lap_start=lap_start)
    telemetry = remuestrear_vuelta_en_malla_espacial(car_data, pos_data)
    if telemetry.empty or "Distance" not in telemetry.columns:
        return pd.DataFrame()
    return telemetry


def _normalizar_esquema_salida(lap_data: pd.DataFrame) -> pd.DataFrame:
    """Fuerza las columnas, tipos y orden del Parquet raw."""
    salida = lap_data.reindex(columns=OUTPUT_COLUMNS).copy()
    salida = salida.astype(_TIPOS_SALIDA)
    for columna in ("Stint", "TyreLife"):
        salida[columna] = pd.to_numeric(salida[columna], errors="coerce")
    for columna in ("FreshTyre", "Rainfall"):
        salida[columna] = salida[columna].fillna(False).astype(bool)
    return salida


def _inicio_fin_sesion(
    session: dict[str, Any],
    laps: list[dict[str, Any]],
    race_control: list[dict[str, Any]] | None = None,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Resuelve inicio y fin real de sesion (cubriendo carreras retrasadas o con roja)."""
    ventanas = [
        ventana
        for lap in laps
        if (ventana := _calcular_ventana_vuelta(lap)) is not None
    ]
    inicios_vuelta = [inicio for inicio, _ in ventanas]
    fines_candidatos = [fin for _, fin in ventanas]

    inicio_sesion = _fecha_utc(session.get("date_start"))
    if pd.isna(inicio_sesion):
        inicio_sesion = min(inicios_vuelta) if inicios_vuelta else pd.NaT

    fin_programado = _fecha_utc(session.get("date_end"))
    if pd.notna(fin_programado):
        fines_candidatos.append(fin_programado)

    for registro in race_control or []:
        instante = _fecha_utc(registro.get("date"))
        if pd.notna(instante):
            fines_candidatos.append(instante)

    fin_sesion = max(fines_candidatos) if fines_candidatos else inicio_sesion
    return inicio_sesion, fin_sesion


def extraer_telemetria_piloto_openf1(
    cliente: ClienteOpenF1,
    session: dict[str, Any],
    tablas: dict[str, list[dict[str, Any]]],
    year: int,
    grand_prix: str,
    driver: str,
    team: str | None,
    driver_number: int,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Extrae la telemetria de las vueltas limpias de un piloto en una sesion."""
    vueltas_piloto = _filtrar_por_piloto(tablas.get("laps", []), driver_number)
    if not vueltas_piloto:
        print(f"  - {driver}: descartado (no corrio este GP o no hay vueltas)")
        return pd.DataFrame(), {}

    stints_piloto = _filtrar_por_piloto(tablas.get("stints", []), driver_number)
    pit_piloto = _filtrar_por_piloto(tablas.get("pit", []), driver_number)
    pit_laps = {
        int(num)
        for registro in pit_piloto
        if (num := _numero(registro.get("lap_number"))) is not None
    }

    race_control = tablas.get("race_control", [])
    inicio_sesion, fin_sesion = _inicio_fin_sesion(
        session, tablas.get("laps", vueltas_piloto), race_control
    )
    intervalos = obtener_intervalos_bandera_no_verde(race_control, fin_sesion)
    vueltas_limpias = seleccionar_vueltas_limpias_openf1(
        vueltas_piloto, pit_laps, intervalos
    )
    if not vueltas_limpias:
        print(f"  - {driver}: sin vueltas limpias")
        return pd.DataFrame(), {}

    ventanas = [
        (lap, ventana[0], ventana[1])
        for lap in vueltas_limpias
        if (ventana := _calcular_ventana_vuelta(lap)) is not None
    ]
    ventana_inicio = min(ini for _, ini, _ in ventanas) - pd.to_timedelta(2, unit="s")
    ventana_fin = max(fin for _, _, fin in ventanas) + pd.to_timedelta(2, unit="s")

    params_coche = {
        "driver_number": driver_number,
        "session_key": session.get("session_key"),
        "date>": ventana_inicio.tz_convert("UTC").isoformat(),
        "date<": ventana_fin.tz_convert("UTC").isoformat(),
    }
    inicio_naive = _fechas_utc_naive(inicio_sesion)
    car_df = _preparar_car_data(
        cliente.obtener("/car_data", params_coche), inicio_naive
    )
    pos_df = _preparar_posicion(
        cliente.obtener("/location", params_coche), inicio_naive
    )
    if car_df.empty:
        return pd.DataFrame(), {}

    weather_data = normalizar_meteorologia_openf1(
        tablas.get("weather", []), inicio_sesion
    )
    extracted_laps: list[pd.DataFrame] = []
    missing_columns: Counter[str] = Counter()

    for lap, inicio, fin in ventanas:
        ini_naive = _fechas_utc_naive(inicio)
        fin_naive = _fechas_utc_naive(fin)
        lap_car = car_df[car_df["Date"].between(ini_naive, fin_naive)]
        lap_pos = (
            pos_df[pos_df["Date"].between(ini_naive, fin_naive)]
            if not pos_df.empty
            else pos_df
        )
        try:
            lap_telemetry = extraer_telemetria_vuelta_openf1(
                lap_car, lap_pos, inicio_sesion, lap_start=inicio
            )
        except Exception as error:
            print(f"    Vuelta {lap.get('lap_number')} descartada ({error})")
            continue

        if lap_telemetry.empty:
            continue

        missing_columns.update(set(TELEMETRY_COLUMNS) - set(lap_telemetry.columns))
        lap_with_weather = unir_meteorologia_en_vuelta(lap_telemetry, weather_data)
        lap_metadata = construir_metadatos_vuelta_openf1(
            lap, stints_piloto, year, grand_prix, driver, team
        )
        extracted_laps.append(anadir_metadatos_vuelta(lap_with_weather, lap_metadata))

    if not extracted_laps:
        return pd.DataFrame(), dict(missing_columns)

    return _normalizar_esquema_salida(pd.concat(extracted_laps, ignore_index=True)), (
        dict(missing_columns)
    )


def _cargar_tablas_sesion(
    cliente: ClienteOpenF1, session_key: Any
) -> dict[str, list[dict[str, Any]]]:
    params = {"session_key": session_key}
    return {
        "drivers": cliente.obtener("/drivers", params),
        "laps": cliente.obtener("/laps", params),
        "stints": cliente.obtener("/stints", params),
        "pit": cliente.obtener("/pit", params),
        "weather": cliente.obtener("/weather", params),
        "race_control": cliente.obtener("/race_control", params),
    }


def _mapa_pilotos(drivers: list[dict[str, Any]]) -> dict[str, tuple[int, str | None]]:
    pilotos: dict[str, tuple[int, str | None]] = {}
    for driver in drivers:
        acronimo = str(driver.get("name_acronym") or "").strip().upper()
        numero = _numero(driver.get("driver_number"))
        if acronimo and numero is not None:
            pilotos[acronimo] = (int(numero), driver.get("team_name"))
    return pilotos


def ejecutar_extraccion() -> None:
    """Ejecuta la extraccion OpenF1 para temporadas, carreras y pilotos configurados."""
    imprimir_fase("PHASE 1 - EXTRACT DATA")
    print(f"Modo de extraccion: {config.extract.run_mode}")
    print(
        f"Parametros: years={config.extract.years} | "
        f"session={config.extract.session_name} | "
        f"grid_step_meters={config.signal.grid_step_meters} | "
        f"max_laps_per_driver={config.extract.max_laps_per_driver}"
    )

    asegurar_directorios(
        [
            config.paths.cache_dir,
            config.paths.raw_data_dir,
            config.paths.interim_data_dir,
            config.paths.processed_data_dir,
            config.paths.feature_selection_dir,
            config.paths.models_dir,
            config.paths.evaluation_dir,
        ]
    )

    cliente = ClienteOpenF1()
    written_files: set[Path] = set()
    total_rows = 0
    total_laps = 0
    sessions_loaded = 0
    sessions_skipped = 0
    missing_columns: Counter[str] = Counter()

    for year in config.extract.years:
        try:
            grand_prix_list = config.extract.gps_by_year[year]
            driver_list = config.extract.drivers_by_year[year]
        except KeyError as error:
            print(f"Ano {year} descartado: falta una clave en config -> {error}")
            continue

        for grand_prix in grand_prix_list:
            print(
                f"Cargando sesion: {year} {grand_prix} "
                f"({config.extract.session_name})"
            )
            try:
                session = obtener_sesion_carrera(
                    cliente, year, grand_prix, config.extract.session_name
                )
                if session is None:
                    raise ValueError("no disponible")
                tablas = _cargar_tablas_sesion(cliente, session.get("session_key"))
            except Exception as error:
                print(f"Sesion descartada: {year} {grand_prix} -> {error}")
                sessions_skipped += 1
                continue

            if not tablas["laps"]:
                print(f"Sesion descartada: {year} {grand_prix} (sin vueltas)")
                sessions_skipped += 1
                continue
            sessions_loaded += 1

            pilotos = _mapa_pilotos(tablas["drivers"])
            grand_prix_tag = crear_nombre_seguro(grand_prix)

            for driver in driver_list:
                if driver not in pilotos:
                    continue
                driver_number, team = pilotos[driver]
                print(f"Extrayendo piloto {driver}...")
                try:
                    driver_data, driver_missing = extraer_telemetria_piloto_openf1(
                        cliente,
                        session,
                        tablas,
                        year,
                        grand_prix,
                        driver,
                        team,
                        driver_number,
                    )
                except Exception as error:
                    print(f"  - {driver}: descartado por error HTTP/datos ({error})")
                    continue

                missing_columns.update(driver_missing)
                if driver_data.empty:
                    continue

                output_file = (
                    config.paths.raw_data_dir
                    / f"{year}_{grand_prix_tag}_{driver}_{config.extract.session_type}.parquet"
                )
                driver_data.to_parquet(output_file, index=False)
                written_files.add(output_file)

                driver_rows = len(driver_data)
                driver_laps = driver_data["LapUID"].nunique()
                total_rows += driver_rows
                total_laps += driver_laps

                print(f"  Guardado: {output_file}")
                print(f"  Filas: {driver_rows:,} | Vueltas: {driver_laps}")

    # Limpiamos parquets obsoletos solo tras completar una extraccion valida.
    if written_files:
        for old_file in config.paths.raw_data_dir.glob("*.parquet"):
            if old_file not in written_files:
                old_file.unlink()

    summary_path = config.paths.artifacts_dir / "extraction_summary.json"
    escribir_resumen(
        summary_path,
        phase="extraction",
        scopes=["extract", "openf1", "signal"],
        body={
            "source": "openf1",
            "total_rows": total_rows,
            "total_laps": total_laps,
            "sessions_loaded": sessions_loaded,
            "sessions_skipped": sessions_skipped,
            "missing_columns_per_session": dict(missing_columns),
        },
    )
    print(f"Resumen guardado: {summary_path}")
    print(
        f"\nExtraccion terminada. Filas totales: {total_rows:,}, "
        f"vueltas totales: {total_laps:,}"
    )


if __name__ == "__main__":
    ejecutar_extraccion()
