"""Fase 1: extrae telemetria limpia a 1 Hz con FastF1 y la guarda en parquet."""

from __future__ import annotations

import fastf1
import pandas as pd

from src import config
from src.data_pipeline import TELEMETRY_COLUMNS, is_clean_lap, merge_weather_into_lap
from src.utils import build_lap_uid, ensure_directories, print_phase, safe_name


def _build_resample_rule(sample_rate_hz: int) -> str:
    """Convierte una frecuencia en Hz en una regla de resample para pandas."""
    milliseconds = int(round(1000 / sample_rate_hz))
    return f"{milliseconds}ms"


def _normalize_integer_channel(telemetry: pd.DataFrame, column_name: str, dtype: str) -> None:
    """Normaliza un canal discreto y lo convierte al tipo entero indicado."""
    if column_name not in telemetry.columns:
        return

    telemetry[column_name] = (
        pd.to_numeric(telemetry[column_name], errors="coerce")
        .ffill()
        .bfill()
        .fillna(0)
        .astype(dtype)
    )


def get_clean_laps_for_driver(session, driver: str):
    """Devuelve las vueltas limpias disponibles para un piloto en una sesion."""
    driver_laps = session.laps.pick_drivers([driver])
    if driver_laps.empty:
        print(f"  - {driver}: descartado (no corrio este GP o no hay vueltas)")
        return driver_laps

    clean_mask = driver_laps.apply(
        lambda lap_row: is_clean_lap(lap_row, config.CLEAN_TRACK_STATUS),
        axis=1,
    )
    clean_laps = driver_laps[clean_mask]

    if config.USE_SMALL_SAMPLE and config.MAX_LAPS_PER_DRIVER is not None:
        clean_laps = clean_laps.head(config.MAX_LAPS_PER_DRIVER)

    return clean_laps


def extract_lap_telemetry(lap) -> pd.DataFrame:
    """Extrae la telemetria de una vuelta a frecuencia fija."""
    resample_rule = _build_resample_rule(config.SAMPLE_RATE_HZ)

    car_data = lap.get_car_data(interpolate_edges=True).add_distance()
    position_data = lap.get_pos_data(interpolate_edges=True)

    resampled_car_data = car_data.resample_channels(rule=resample_rule)
    resampled_position_data = position_data.resample_channels(rule=resample_rule)

    position_columns = [column for column in ["Date", "X", "Y"] if column in resampled_position_data.columns]
    telemetry = resampled_car_data.merge(
        resampled_position_data[position_columns],
        on="Date",
        how="left",
    )
    telemetry = telemetry.sort_values("Date", kind="mergesort").reset_index(drop=True)

    if "X" in telemetry.columns:
        telemetry["X"] = pd.to_numeric(telemetry["X"], errors="coerce").interpolate(limit_direction="both")
    if "Y" in telemetry.columns:
        telemetry["Y"] = pd.to_numeric(telemetry["Y"], errors="coerce").interpolate(limit_direction="both")

    _normalize_integer_channel(telemetry, "Brake", "int8")
    _normalize_integer_channel(telemetry, "DRS", "int16")
    _normalize_integer_channel(telemetry, "nGear", "int8")

    available_columns = [column for column in TELEMETRY_COLUMNS if column in telemetry.columns]
    if "Distance" not in available_columns:
        return pd.DataFrame()

    return telemetry[available_columns].copy()


def build_lap_metadata(lap, year: int, grand_prix: str, driver: str) -> dict[str, object]:
    """Construye los metadatos que se anaden a cada muestra de una vuelta."""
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
        "LapUID": build_lap_uid(year, grand_prix, driver, lap_number),
    }


def add_lap_metadata(lap_data: pd.DataFrame, metadata: dict[str, object]) -> pd.DataFrame:
    """Anade los metadatos de vuelta a cada fila de telemetria."""
    lap_with_metadata = lap_data.copy()
    for column_name, value in metadata.items():
        lap_with_metadata[column_name] = value

    lap_with_metadata["SampleInLap"] = range(len(lap_with_metadata))
    return lap_with_metadata


def extract_driver_telemetry(session, year: int, grand_prix: str, driver: str) -> pd.DataFrame:
    """Extrae la telemetria de vueltas limpias para un piloto en una sesion."""
    clean_laps = get_clean_laps_for_driver(session, driver)
    if clean_laps.empty:
        print(f"  - {driver}: sin vueltas limpias")
        return pd.DataFrame()

    weather_data = session.weather_data.copy()
    extracted_laps: list[pd.DataFrame] = []

    for _, lap in clean_laps.iterlaps():
        try:
            lap_telemetry = extract_lap_telemetry(lap)
        except Exception as error:
            print(f"    Vuelta {lap['LapNumber']} descartada ({error})")
            continue

        if lap_telemetry.empty:
            continue

        lap_with_weather = merge_weather_into_lap(lap_telemetry, weather_data)
        lap_metadata = build_lap_metadata(lap, year, grand_prix, driver)
        lap_ready = add_lap_metadata(lap_with_weather, lap_metadata)
        extracted_laps.append(lap_ready)

    if not extracted_laps:
        return pd.DataFrame()

    return pd.concat(extracted_laps, ignore_index=True)


def run_extraction() -> None:
    """Ejecuta la extraccion FastF1 para temporadas, carreras y pilotos configurados."""
    print_phase("PHASE 1 - EXTRACT DATA")
    print(f"Modo de extraccion: {config.RUN_MODE}")

    ensure_directories(
        [
            config.CACHE_DIR,
            config.RAW_DATA_DIR,
            config.INTERIM_DATA_DIR,
            config.PROCESSED_DATA_DIR,
            config.FEATURE_SELECTION_DIR,
            config.MODELS_DIR,
            config.EVALUATION_DIR,
        ]
    )

    fastf1.Cache.enable_cache(str(config.CACHE_DIR))

    total_rows = 0
    total_laps = 0

    for year in config.YEARS:
        try:
            grand_prix_list = config.GPS_BY_YEAR[year]
            driver_list = config.DRIVERS_BY_YEAR[year]
        except KeyError as error:
            print(f"Ano {year} descartado: falta una clave en config -> {error}")
            continue

        for grand_prix in grand_prix_list:
            print(f"Cargando sesion: {year} {grand_prix} ({config.SESSION_TYPE})")
            try:
                session = fastf1.get_session(year, grand_prix, config.SESSION_TYPE)
                session.load()
            except Exception as error:
                print(f"Sesion descartada: {year} {grand_prix} ({config.SESSION_TYPE}) -> {error}")
                continue

            grand_prix_tag = safe_name(grand_prix)

            for driver in driver_list:
                print(f"Extrayendo piloto {driver}...")
                driver_data = extract_driver_telemetry(session, year, grand_prix, driver)
                if driver_data.empty:
                    continue

                output_file = (
                    config.RAW_DATA_DIR
                    / f"{year}_{grand_prix_tag}_{driver}_{config.SESSION_TYPE}.parquet"
                )
                driver_data.to_parquet(output_file, index=False)

                driver_rows = len(driver_data)
                driver_laps = driver_data["LapUID"].nunique()
                total_rows += driver_rows
                total_laps += driver_laps

                print(f"  Guardado: {output_file}")
                print(f"  Filas: {driver_rows:,} | Vueltas: {driver_laps}")

    print(f"\nExtraccion terminada. Filas totales: {total_rows:,}, vueltas totales: {total_laps}")


if __name__ == "__main__":
    run_extraction()
