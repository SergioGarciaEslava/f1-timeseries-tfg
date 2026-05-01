"""Reglas a nivel de vuelta: limpieza y criterios de aceptacion."""

from __future__ import annotations

import pandas as pd


def es_vuelta_limpia(lap_row: pd.Series, clean_track_status: str) -> bool:
    """Comprueba si una vuelta cumple las reglas de limpieza del proyecto.

    Por que: descartamos vueltas con safety car, bandera roja, pit-in/out o
    marcadas como imprecisas. Su dinamica no es la del ritmo de carrera, asi
    que entrenar con ellas degrada el modelo.
    """
    is_accurate = bool(lap_row.get("IsAccurate", True))
    has_no_pit = pd.isna(lap_row.get("PitInTime")) and pd.isna(
        lap_row.get("PitOutTime")
    )
    is_not_deleted = not bool(lap_row.get("Deleted", False))
    track_status = str(lap_row.get("TrackStatus", clean_track_status))
    has_green_flag = track_status == str(clean_track_status)

    return is_accurate and has_no_pit and is_not_deleted and has_green_flag
