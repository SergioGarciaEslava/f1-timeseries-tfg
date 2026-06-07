"""Lap-level train/test splitting shared by data and train phases."""

import pandas as pd

from src.config import config


def split_lap_ids(lap_metadata: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split cronologico por LapUID: test queda al final del eje temporal."""
    unique_laps = (
        lap_metadata[["LapUID", "Year"]]
        .drop_duplicates("LapUID")
        .sort_values(["Year", "LapUID"], kind="mergesort")
    )
    if len(unique_laps) < 2:
        raise ValueError(
            "Se necesitan al menos 2 vueltas para hacer el split train/test."
        )

    test_lap_count = max(1, int(round(len(unique_laps) * config.train.test_lap_ratio)))
    test_lap_count = min(test_lap_count, len(unique_laps) - 1)

    train_laps = unique_laps.iloc[:-test_lap_count]["LapUID"].tolist()
    test_laps = unique_laps.iloc[-test_lap_count:]["LapUID"].tolist()
    return sorted(train_laps), sorted(test_laps)
