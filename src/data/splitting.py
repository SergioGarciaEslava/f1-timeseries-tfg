"""Lap-level chronological splitting shared by data and train phases."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from src.config import config
from src.config.rosters import FULL_GPS_BY_YEAR
from src.utils import crear_nombre_seguro

_LAP_UID_PATTERN = re.compile(r"^(\d{4})_(.+)_([A-Z]{3})_lap_(\d+)$")
SPLIT_METADATA_COLUMNS = ["LapUID", "Year", "GP", "LapNumber", "Driver"]
SPLIT_ASSIGNMENT_FILE = config.paths.feature_selection_dir / "lap_splits.json"
_CALENDARIO_RONDAS: dict[int, dict[str, int]] = {
    year: {
        crear_nombre_seguro(gp): round_num for round_num, gp in enumerate(gps, start=1)
    }
    for year, gps in FULL_GPS_BY_YEAR.items()
}


def obtener_numero_ronda(year: int, grand_prix: str) -> int:
    """Devuelve el numero de ronda (1-based) del GP dentro del calendario del ano."""
    calendario = _CALENDARIO_RONDAS.get(int(year))
    if calendario is None:
        raise ValueError(f"No hay calendario definido para el ano {year}.")

    numero_ronda = calendario.get(crear_nombre_seguro(grand_prix))
    if numero_ronda is None:
        raise ValueError(f"El GP '{grand_prix}' no aparece en el calendario de {year}.")
    return numero_ronda


def _rellenar_con_fallback(
    df: pd.DataFrame, column_name: str, fallback: pd.Series
) -> pd.Series:
    if column_name in df.columns:
        return df[column_name].where(df[column_name].notna(), fallback)
    return fallback


def ordenar_vueltas_por_calendario(lap_metadata: pd.DataFrame) -> pd.DataFrame:
    """Ordena las vueltas de forma determinista por ano, ronda y numero de vuelta."""
    ordenadas = lap_metadata.drop_duplicates("LapUID").copy()
    if ordenadas.empty:
        return ordenadas.reset_index(drop=True)

    extraidas = ordenadas["LapUID"].astype(str).str.extract(_LAP_UID_PATTERN)
    ordenadas["GP"] = _rellenar_con_fallback(ordenadas, "GP", extraidas[1].fillna(""))
    ordenadas["Driver"] = _rellenar_con_fallback(
        ordenadas, "Driver", extraidas[2].fillna("")
    )
    lap_numbers = _rellenar_con_fallback(
        ordenadas, "LapNumber", extraidas[3].fillna("-1")
    )
    ordenadas["LapNumber"] = pd.to_numeric(lap_numbers, errors="coerce").astype(int)
    ordenadas["Year"] = pd.to_numeric(ordenadas["Year"], errors="coerce").astype(int)

    existing_rounds = (
        pd.to_numeric(ordenadas["RoundNumber"], errors="coerce")
        if "RoundNumber" in ordenadas.columns
        else pd.Series(float("nan"), index=ordenadas.index)
    )
    ordenadas["RoundNumber"] = [
        (
            int(round_val)
            if pd.notna(round_val)
            else obtener_numero_ronda(int(year), str(gp))
        )
        for year, gp, round_val in zip(
            ordenadas["Year"], ordenadas["GP"], existing_rounds
        )
    ]

    return ordenadas.sort_values(
        ["Year", "RoundNumber", "LapNumber", "Driver", "LapUID"],
        kind="mergesort",
    ).reset_index(drop=True)


def dividir_vueltas_cronologicamente(
    lap_metadata: pd.DataFrame,
    test_ratio: float | None = None,
    calibration_ratio: float | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Divide las vueltas en train, calibracion y test respetando el calendario."""
    test_ratio = config.train.test_lap_ratio if test_ratio is None else test_ratio
    calibration_ratio = (
        config.train.calibration_lap_ratio
        if calibration_ratio is None
        else calibration_ratio
    )
    if test_ratio <= 0 or calibration_ratio < 0 or test_ratio + calibration_ratio >= 1:
        raise ValueError(
            "Ratios invalidos: se requiere test_ratio > 0, calibration_ratio >= 0 "
            "y test_ratio + calibration_ratio < 1."
        )

    unique_laps = ordenar_vueltas_por_calendario(lap_metadata)
    n_laps = len(unique_laps)
    min_laps = 3 if calibration_ratio > 0 else 2
    if n_laps < min_laps:
        raise ValueError(
            f"Se necesitan al menos {min_laps} vueltas para hacer el split."
        )

    calibration_count = (
        min(max(1, int(round(n_laps * calibration_ratio))), n_laps - 2)
        if calibration_ratio > 0
        else 0
    )
    test_count = min(
        max(1, int(round(n_laps * test_ratio))),
        n_laps - calibration_count - 1,
    )

    train_end = n_laps - calibration_count - test_count
    calibration_end = train_end + calibration_count
    lap_uids = unique_laps["LapUID"].tolist()
    return (
        lap_uids[:train_end],
        lap_uids[train_end:calibration_end],
        lap_uids[calibration_end:],
    )


def split_lap_ids(lap_metadata: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split cronologico 2-way compatible: test queda al final del eje temporal."""
    train_laps, _, test_laps = dividir_vueltas_cronologicamente(
        lap_metadata,
        calibration_ratio=0.0,
    )
    return train_laps, test_laps


def dividir_por_circuito_reservado(
    lap_metadata: pd.DataFrame,
    held_out_gps: list[str],
) -> tuple[list[str], list[str]]:
    """Divide por circuito dejando fuera los GP reservados para test.

    Recibe:
        lap_metadata: DataFrame con al menos `LapUID` (y opcionalmente `GP`, `Year`).
        held_out_gps: Nombres de GP que se reservan integramente para test.

    Devuelve:
        `(train_laps, test_laps)` disjuntos por GP y ordenados por calendario.
    """
    if not held_out_gps:
        raise ValueError("held_out_gps no puede estar vacio.")

    ordenadas = lap_metadata.drop_duplicates("LapUID").copy()
    if ordenadas.empty:
        raise ValueError("lap_metadata no contiene vueltas.")

    extraidas = ordenadas["LapUID"].astype(str).str.extract(_LAP_UID_PATTERN)
    ordenadas["GP"] = _rellenar_con_fallback(ordenadas, "GP", extraidas[1].fillna(""))
    try:
        ordenadas = ordenar_vueltas_por_calendario(ordenadas)
    except (KeyError, ValueError):
        ordenadas = ordenadas.sort_values("LapUID", kind="mergesort")

    gps_normalizados = {crear_nombre_seguro(gp) for gp in held_out_gps}
    reservado = ordenadas["GP"].map(crear_nombre_seguro).isin(gps_normalizados)

    train_laps = ordenadas.loc[~reservado, "LapUID"].astype(str).tolist()
    test_laps = ordenadas.loc[reservado, "LapUID"].astype(str).tolist()
    if not train_laps or not test_laps:
        raise ValueError(
            "El split por circuito reservado dejo un lado vacio: revisa "
            f"held_out_gps={held_out_gps} frente a los GP disponibles."
        )
    return train_laps, test_laps


def guardar_asignacion_vueltas(
    path: Path,
    train_laps: list[str],
    calibration_laps: list[str],
    test_laps: list[str],
) -> None:
    """Persiste la asignacion por LapUID para compartirla entre fases 3 y 5."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "train_laps": list(train_laps),
        "calibration_laps": list(calibration_laps),
        "test_laps": list(test_laps),
    }
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def cargar_asignacion_vueltas(
    path: Path,
    available_laps: set[str] | None = None,
) -> tuple[list[str], list[str], list[str]] | None:
    """Carga una asignacion persistida de vueltas y la filtra a las disponibles."""
    if not path.exists():
        return None

    with open(path, "r", encoding="utf-8") as file:
        payload = json.load(file)

    train_laps = [str(lap) for lap in payload.get("train_laps", [])]
    calibration_laps = [str(lap) for lap in payload.get("calibration_laps", [])]
    test_laps = [str(lap) for lap in payload.get("test_laps", [])]

    if available_laps is not None:
        assigned = set(train_laps) | set(calibration_laps) | set(test_laps)
        if not available_laps.issubset(assigned):
            return None
        train_laps = [lap for lap in train_laps if lap in available_laps]
        calibration_laps = [lap for lap in calibration_laps if lap in available_laps]
        test_laps = [lap for lap in test_laps if lap in available_laps]

    return train_laps, calibration_laps, test_laps
