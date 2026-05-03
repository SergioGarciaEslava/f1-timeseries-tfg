"""Selectores horizontales (sin sidebar) para navegar los artefactos del dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard import copy as txt
from src.dashboard.data import seleccionar_vuelta_por_defecto


def _selectbox(
    container, label: str, options: list, key: str, help_text: str | None = None
):
    if not options:
        return None
    previous = st.session_state.get(key)
    index = options.index(previous) if previous in options else 0
    return container.selectbox(label, options, index=index, key=key, help=help_text)


def filtros_horizontales(anomaly_by_lap: pd.DataFrame) -> dict:
    if anomaly_by_lap.empty:
        return {"year": None, "gp": None, "driver": None}

    c1, c2, c3 = st.columns(3)

    years = ["Todos"] + sorted(anomaly_by_lap["Year"].dropna().unique().tolist())
    year = _selectbox(c1, "Año", years, "year")
    
    filtered = anomaly_by_lap.copy()
    if year and year != "Todos":
        filtered = filtered.loc[filtered["Year"] == year]

    gps = ["Todos"] + sorted(filtered["GP"].dropna().unique().tolist())
    gp = _selectbox(c2, "GP", gps, "gp")
    if gp and gp != "Todos":
        filtered = filtered.loc[filtered["GP"] == gp]

    drivers = ["Todos"] + sorted(filtered["Driver"].dropna().unique().tolist())
    driver = _selectbox(c3, "Piloto", drivers, "driver")

    return {"year": year if year != "Todos" else None, 
            "gp": gp if gp != "Todos" else None, 
            "driver": driver if driver != "Todos" else None}
