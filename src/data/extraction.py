"""Fase 1: extrae telemetria limpia a 1 Hz con FastF1 y la guarda en parquet."""

from __future__ import annotations

import fastf1
import pandas as pd

from src.config import config
from src.data._summary import escribir_resumen
from src.data.cleaning import unir_meteorologia_en_vuelta
from src.data.cleaning import es_vuelta_limpia
from src.data.quality import detectar_huecos_temporales_brutos
from src.utils import (
    construir_identificador_vuelta,
    asegurar_directorios,
    imprimir_fase,
    crear_nombre_seguro,
)

TELEMETRY_COLUMNS = [
    "Time",
    "SessionTime",
    "Date",
    "Speed",
    "RPM",
    "Throttle",
    "Brake",
    "DRS",
    "nGear",
    "X",
    "Y",
    "Distance",
    "quality_raw_gap",
]


def _construir_regla_remuestreo(sample_rate_hz: int) -> str:
    """Convierte una frecuencia en Hz en una regla de resample para pandas.

    Recibe:
        sample_rate_hz: Frecuencia de muestreo expresada en hercios.

    Devuelve:
        Una cadena con el resultado.
    """
    milliseconds = int(round(1000 / sample_rate_hz))
    return f"{milliseconds}ms"


def _normalizar_canal_entero(
    telemetry: pd.DataFrame, column_name: str, dtype: str
) -> None:
    """Normaliza un canal discreto y lo convierte al tipo entero indicado.

    Recibe:
        telemetry: DataFrame con los canales de telemetria a normalizar.
        column_name: Nombre de la columna o canal que se quiere tratar.
        dtype: Tipo numerico final que se quiere aplicar al canal.

    Devuelve:
        No devuelve ningun valor.
    """
    if column_name not in telemetry.columns:
        return

    telemetry[column_name] = (
        pd.to_numeric(telemetry[column_name], errors="coerce")
        .ffill()
        .fillna(0)
        .astype(dtype)
    )


def obtener_vueltas_limpias_por_piloto(session, driver: str):
    """Devuelve las vueltas limpias disponibles para un piloto en una sesion.

    Recibe:
        session: Sesion de FastF1 que aporta vueltas, telemetria o datos auxiliares.
        driver: Codigo del piloto que se quiere procesar.

    Devuelve:
        El resultado calculado por la funcion.
    """
    driver_laps = session.laps.pick_drivers([driver])
    if driver_laps.empty:
        print(f"  - {driver}: descartado (no corrio este GP o no hay vueltas)")
        return driver_laps

    clean_mask = driver_laps.apply(
        lambda lap_row: es_vuelta_limpia(lap_row, config.extract.clean_track_status),
        axis=1,
    )
    clean_laps = driver_laps[clean_mask]

    if (
        config.extract.use_small_sample
        and config.extract.max_laps_per_driver is not None
    ):
        clean_laps = clean_laps.head(config.extract.max_laps_per_driver)

    return clean_laps


def extraer_telemetria_vuelta(lap) -> pd.DataFrame:
    """Extrae la telemetria de una vuelta a frecuencia fija.

    Recibe:
        lap: Vuelta individual sobre la que trabaja la funcion.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    resample_rule = _construir_regla_remuestreo(config.signal.sample_rate_hz)

    car_data = lap.get_car_data(interpolate_edges=True).add_distance()
    position_data = lap.get_pos_data(interpolate_edges=True)

    resampled_car_data = car_data.resample_channels(rule=resample_rule)
    resampled_position_data = position_data.resample_channels(rule=resample_rule)

    timestamp_column = "Date" if "Date" in resampled_car_data.columns else "Time"
    resampled_car_data["quality_raw_gap"] = detectar_huecos_temporales_brutos(
        car_data,
        resampled_car_data[timestamp_column],
    )

    position_columns = [
        column
        for column in ["Date", "X", "Y"]
        if column in resampled_position_data.columns
    ]
    telemetry = resampled_car_data.merge(
        resampled_position_data[position_columns],
        on="Date",
        how="left",
    )
    telemetry = telemetry.sort_values("Date", kind="mergesort").reset_index(drop=True)

    if "X" in telemetry.columns:
        telemetry["X"] = pd.to_numeric(telemetry["X"], errors="coerce").ffill()
    if "Y" in telemetry.columns:
        telemetry["Y"] = pd.to_numeric(telemetry["Y"], errors="coerce").ffill()

    _normalizar_canal_entero(telemetry, "Brake", "int8")
    _normalizar_canal_entero(telemetry, "DRS", "int16")
    _normalizar_canal_entero(telemetry, "nGear", "int8")
    _normalizar_canal_entero(telemetry, "quality_raw_gap", "int8")

    available_columns = [
        column for column in TELEMETRY_COLUMNS if column in telemetry.columns
    ]
    if "Distance" not in available_columns:
        return pd.DataFrame()

    return telemetry[available_columns].copy()


def construir_metadatos_vuelta(
    lap, year: int, grand_prix: str, driver: str
) -> dict[str, object]:
    """Construye los metadatos que se anaden a cada muestra de una vuelta.

    Recibe:
        lap: Vuelta individual sobre la que trabaja la funcion.
        year: Ano de la temporada que se esta usando.
        grand_prix: Nombre del gran premio asociado a la operacion.
        driver: Codigo del piloto que se quiere procesar.

    Devuelve:
        Un diccionario con los datos generados.
    """
    lap_number = int(lap["LapNumber"])
    return {
        "Year": year,
        "GP": grand_prix,
        "Driver": driver,
        "Team": lap.get("Team"),
        "Stint": lap.get("Stint"),
        "Compound": lap.get("Compound"),
        "TyreLife": lap.get("TyreLife"),
        "FreshTyre": lap.get("FreshTyre"),
        "LapNumber": lap_number,
        "LapUID": construir_identificador_vuelta(year, grand_prix, driver, lap_number),
    }


def anadir_metadatos_vuelta(
    lap_data: pd.DataFrame, metadata: dict[str, object]
) -> pd.DataFrame:
    """Anade los metadatos de vuelta a cada fila de telemetria.

    Recibe:
        lap_data: DataFrame con las muestras de una vuelta.
        metadata: Diccionario con metadatos que se anaden a una vuelta.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    lap_with_metadata = lap_data.copy()
    for column_name, value in metadata.items():
        lap_with_metadata[column_name] = value

    lap_with_metadata["SampleInLap"] = range(len(lap_with_metadata))
    return lap_with_metadata


def extraer_telemetria_piloto(
    session, year: int, grand_prix: str, driver: str
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Extrae la telemetria de vueltas limpias para un piloto en una sesion.

    Recibe:
        session: Sesion de FastF1 que aporta vueltas, telemetria o datos auxiliares.
        year: Ano de la temporada que se esta usando.
        grand_prix: Nombre del gran premio asociado a la operacion.
        driver: Codigo del piloto que se quiere procesar.

    Devuelve:
        Un `DataFrame` con el resultado de la operacion.
    """
    clean_laps = obtener_vueltas_limpias_por_piloto(session, driver)
    if clean_laps.empty:
        print(f"  - {driver}: sin vueltas limpias")
        return pd.DataFrame(), {}

    weather_data = session.weather_data.copy()
    extracted_laps: list[pd.DataFrame] = []
    missing_columns: dict[str, int] = {}

    for _, lap in clean_laps.iterlaps():
        try:
            lap_telemetry = extraer_telemetria_vuelta(lap)
        except Exception as error:
            print(f"    Vuelta {lap['LapNumber']} descartada ({error})")
            continue

        if lap_telemetry.empty:
            continue

        for column in set(TELEMETRY_COLUMNS) - set(lap_telemetry.columns):
            missing_columns[column] = missing_columns.get(column, 0) + 1

        lap_with_weather = unir_meteorologia_en_vuelta(lap_telemetry, weather_data)
        lap_metadata = construir_metadatos_vuelta(lap, year, grand_prix, driver)
        lap_ready = anadir_metadatos_vuelta(lap_with_weather, lap_metadata)
        extracted_laps.append(lap_ready)

    if not extracted_laps:
        return pd.DataFrame(), missing_columns

    return pd.concat(extracted_laps, ignore_index=True), missing_columns


def ejecutar_extraccion() -> None:
    """Ejecuta la extraccion FastF1 para temporadas, carreras y pilotos configurados.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        No devuelve ningun valor.
    """
    imprimir_fase("PHASE 1 - EXTRACT DATA")
    print(f"Modo de extraccion: {config.extract.run_mode}")
    print(
        f"Parametros: years={config.extract.years} | "
        f"session={config.extract.session_type} | "
        f"sample_rate_hz={config.signal.sample_rate_hz} | "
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
    for old_file in config.paths.raw_data_dir.glob("*.parquet"):
        old_file.unlink()

    fastf1.Cache.enable_cache(str(config.paths.cache_dir))

    total_rows = 0
    total_laps = 0
    sessions_loaded = 0
    sessions_skipped = 0
    missing_columns: dict[str, int] = {}

    for year in config.extract.years:
        try:
            grand_prix_list = config.extract.gps_by_year[year]
            driver_list = config.extract.drivers_by_year[year]
        except KeyError as error:
            print(f"Ano {year} descartado: falta una clave en config -> {error}")
            continue

        for grand_prix in grand_prix_list:
            print(
                f"Cargando sesion: {year} {grand_prix} ({config.extract.session_type})"
            )
            try:
                session = fastf1.get_session(
                    year, grand_prix, config.extract.session_type
                )
                session.load()
            except Exception as error:
                print(
                    f"Sesion descartada: {year} {grand_prix} ({config.extract.session_type}) -> {error}"
                )
                sessions_skipped += 1
                continue
            sessions_loaded += 1

            grand_prix_tag = crear_nombre_seguro(grand_prix)

            for driver in driver_list:
                print(f"Extrayendo piloto {driver}...")
                driver_data, driver_missing_columns = extraer_telemetria_piloto(
                    session, year, grand_prix, driver
                )
                for column, count in driver_missing_columns.items():
                    missing_columns[column] = missing_columns.get(column, 0) + count
                if driver_data.empty:
                    continue

                output_file = (
                    config.paths.raw_data_dir
                    / f"{year}_{grand_prix_tag}_{driver}_{config.extract.session_type}.parquet"
                )
                driver_data.to_parquet(output_file, index=False)

                driver_rows = len(driver_data)
                driver_laps = driver_data["LapUID"].nunique()
                total_rows += driver_rows
                total_laps += driver_laps

                print(f"  Guardado: {output_file}")
                print(f"  Filas: {driver_rows:,} | Vueltas: {driver_laps}")

    summary_path = config.paths.artifacts_dir / "extraction_summary.json"
    escribir_resumen(
        summary_path,
        phase="extraction",
        scopes=["extract", "signal"],
        body={
            "total_rows": total_rows,
            "total_laps": total_laps,
            "sessions_loaded": sessions_loaded,
            "sessions_skipped": sessions_skipped,
            "missing_columns_per_session": missing_columns,
        },
    )
    print(f"Resumen guardado: {summary_path}")
    print(
        f"\nExtraccion terminada. Filas totales: {total_rows:,}, vueltas totales: {total_laps}"
    )


if __name__ == "__main__":
    ejecutar_extraccion()
