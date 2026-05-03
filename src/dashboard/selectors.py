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


def filtros_horizontales(anomaly_by_lap: pd.DataFrame, scores: pd.DataFrame) -> dict:
    """Renderiza 5 selectboxes en fila horizontal y devuelve el contexto seleccionado."""
    if anomaly_by_lap.empty:
        return {
            "year": None,
            "gp": None,
            "driver": None,
            "lap_uid": None,
            "sample_in_lap": None,
        }

    default_lap_uid = seleccionar_vuelta_por_defecto(anomaly_by_lap)
    st.session_state.setdefault("lap_uid", default_lap_uid)

    c1, c2, c3, c4, c5 = st.columns(5)

    years = sorted(anomaly_by_lap["Year"].dropna().unique().tolist())
    year = _selectbox(c1, txt.FILTRO_YEAR, years, "year")
    filtered = (
        anomaly_by_lap.loc[anomaly_by_lap["Year"] == year] if year else anomaly_by_lap
    )

    gps = sorted(filtered["GP"].dropna().unique().tolist())
    gp = _selectbox(c2, txt.FILTRO_GP, gps, "gp")
    filtered = filtered.loc[filtered["GP"] == gp] if gp else filtered

    drivers = sorted(filtered["Driver"].dropna().unique().tolist())
    driver = _selectbox(c3, txt.FILTRO_DRIVER, drivers, "driver")
    filtered = filtered.loc[filtered["Driver"] == driver] if driver else filtered

    lap_options = filtered.sort_values("max_anomaly_score", ascending=False)
    lap_labels = {
        row.LapUID: f"L{row.LapNumber} · score {row.max_anomaly_score:.2f}"
        for row in lap_options.itertuples()
    }
    lap_uid = _selectbox(c4, txt.FILTRO_LAP, list(lap_labels.keys()), "lap_uid")

    lap_scores = (
        scores.loc[scores["LapUID"].astype(str) == str(lap_uid)].copy()
        if lap_uid
        else pd.DataFrame()
    )
    lap_scores = lap_scores.sort_values("anomaly_score", ascending=False)
    sample_options = (
        lap_scores["SampleInLap"].dropna().astype(int).tolist()
        if not lap_scores.empty
        else []
    )
    sample_in_lap = _selectbox(
        c5,
        txt.FILTRO_ANOMALIA,
        sample_options,
        "sample_in_lap",
        help_text="Anomalías ordenadas por score descendente.",
    )

    return {
        "year": year,
        "gp": gp,
        "driver": driver,
        "lap_uid": lap_uid,
        "sample_in_lap": sample_in_lap,
    }
