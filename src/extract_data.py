"""Phase 1: extract clean 1 Hz telemetry from FastF1 and save parquet files."""

from __future__ import annotations

import pandas as pd
import fastf1

from src import config
from src.data_pipeline import TELEMETRY_COLUMNS, is_clean_lap, merge_weather_into_lap
from src.utils import build_lap_uid, ensure_directories, print_phase, safe_name


def extract_driver_telemetry(session, year: int, grand_prix: str, driver: str) -> pd.DataFrame:
    """Extract clean lap telemetry for one driver in one session."""
    laps = session.laps.pick_drivers([driver])
    if laps.empty:
        print(f"  - {driver}: skipped (did not race this GP or no laps available)")
        return pd.DataFrame()

    clean_mask = laps.apply(
        lambda lap_row: is_clean_lap(lap_row, config.CLEAN_TRACK_STATUS),
        axis=1,
    )
    clean_laps = laps[clean_mask]

    if config.USE_SMALL_SAMPLE and config.MAX_LAPS_PER_DRIVER is not None:
        clean_laps = clean_laps.head(config.MAX_LAPS_PER_DRIVER)

    if clean_laps.empty:
        print(f"  - {driver}: no clean laps")
        return pd.DataFrame()

    weather_data = session.weather_data.copy()
    extracted_laps: list[pd.DataFrame] = []

    for _, lap in clean_laps.iterlaps():
        try:
            telemetry = lap.get_telemetry(frequency=config.SAMPLE_RATE_HZ).add_distance()
        except Exception as error:
            print(f"    Lap {lap['LapNumber']} skipped ({error})")
            continue

        available_cols = [col for col in TELEMETRY_COLUMNS if col in telemetry.columns]
        if "Distance" not in available_cols:
            continue

        lap_data = telemetry[available_cols].copy()
        lap_data = merge_weather_into_lap(lap_data, weather_data)

        lap_number = int(lap["LapNumber"])
        lap_data["Year"] = year
        lap_data["GP"] = grand_prix
        lap_data["Driver"] = driver
        lap_data["Team"] = lap.get("Team")
        lap_data["Stint"] = lap.get("Stint")
        lap_data["Compound"] = lap.get("Compound")
        lap_data["TyreLife"] = lap.get("TyreLife")
        lap_data["FreshTyre"] = lap.get("FreshTyre")
        lap_data["LapNumber"] = lap_number
        lap_data["LapUID"] = build_lap_uid(year, grand_prix, driver, lap_number)
        lap_data["SampleInLap"] = range(len(lap_data))

        extracted_laps.append(lap_data)

    if not extracted_laps:
        return pd.DataFrame()

    driver_data = pd.concat(extracted_laps, ignore_index=True)
    return driver_data


def run_extraction() -> None:
    """Run FastF1 extraction for configured seasons, races and drivers."""
    print_phase("PHASE 1 - EXTRACT DATA")
    print(f"Extraction mode: {config.RUN_MODE}")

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
            gp_list = config.GPS_BY_YEAR[year]
            driver_list = config.DRIVERS_BY_YEAR[year]
        except KeyError as error:
            print(f"Year {year} skipped: missing key in config -> {error}")
            continue

        for grand_prix in gp_list:
            print(f"Loading session: {year} {grand_prix} ({config.SESSION_TYPE})")
            try:
                session = fastf1.get_session(year, grand_prix, config.SESSION_TYPE)
                session.load()
            except Exception as error:
                print(f"Session skipped: {year} {grand_prix} ({config.SESSION_TYPE}) -> {error}")
                continue

            gp_file_tag = safe_name(grand_prix)

            for driver in driver_list:
                print(f"Extracting driver {driver}...")
                driver_data = extract_driver_telemetry(session, year, grand_prix, driver)

                if driver_data.empty:
                    continue

                output_file = (
                    config.RAW_DATA_DIR
                    / f"{year}_{gp_file_tag}_{driver}_{config.SESSION_TYPE}.parquet"
                )
                driver_data.to_parquet(output_file, index=False)

                rows = len(driver_data)
                laps = driver_data["LapUID"].nunique()
                total_rows += rows
                total_laps += laps

                print(f"  Saved: {output_file}")
                print(f"  Rows: {rows:,} | Laps: {laps}")

    print(f"\nExtraction finished. Total rows: {total_rows:,}, total laps: {total_laps}")


if __name__ == "__main__":
    run_extraction()
