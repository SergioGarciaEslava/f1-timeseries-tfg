"""Selectores de Streamlit para navegar los artefactos del dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard.data import seleccionar_vuelta_por_defecto


def _selectbox(label: str, options: list, key: str):
    if not options:
        return None
    previous = st.session_state.get(key)
    index = options.index(previous) if previous in options else 0
    return st.sidebar.selectbox(label, options, index=index, key=key)


def seleccionar_contexto(anomaly_by_lap: pd.DataFrame, scores: pd.DataFrame) -> dict:
    """Renderiza filtros encadenados y devuelve la seleccion actual."""
    if anomaly_by_lap.empty:
        return {"lap_uid": None, "sample_in_lap": None}

    default_lap_uid = seleccionar_vuelta_por_defecto(anomaly_by_lap)
    st.session_state.setdefault("lap_uid", default_lap_uid)

    years = sorted(anomaly_by_lap["Year"].dropna().unique().tolist())
    year = _selectbox("Year", years, "year")
    filtered = (
        anomaly_by_lap.loc[anomaly_by_lap["Year"] == year] if year else anomaly_by_lap
    )

    gps = sorted(filtered["GP"].dropna().unique().tolist())
    gp = _selectbox("GP", gps, "gp")
    filtered = filtered.loc[filtered["GP"] == gp] if gp else filtered

    drivers = sorted(filtered["Driver"].dropna().unique().tolist())
    driver = _selectbox("Driver", drivers, "driver")
    filtered = filtered.loc[filtered["Driver"] == driver] if driver else filtered

    lap_options = filtered.sort_values("max_anomaly_score", ascending=False)[
        ["LapUID", "LapNumber", "max_anomaly_score"]
    ]
    lap_labels = {
        row.LapUID: f"Lap {row.LapNumber} - score {row.max_anomaly_score:.3f}"
        for row in lap_options.itertuples()
    }
    lap_uid = _selectbox("Lap", list(lap_labels.keys()), "lap_uid")
    if lap_uid:
        st.sidebar.caption(lap_labels.get(lap_uid, ""))

    lap_scores = scores.loc[scores["LapUID"].astype(str) == str(lap_uid)].copy()
    lap_scores = lap_scores.sort_values("anomaly_score", ascending=False)
    sample_options = lap_scores["SampleInLap"].dropna().astype(int).tolist()
    sample_labels = {
        int(row.SampleInLap): (
            f"#{idx} - sample {int(row.SampleInLap)} - score {row.anomaly_score:.3f}"
        )
        for idx, row in enumerate(lap_scores.itertuples(), start=1)
    }
    sample_in_lap = _selectbox("Anomaly index", sample_options, "sample_in_lap")
    if sample_in_lap is not None:
        st.sidebar.caption(sample_labels.get(int(sample_in_lap), ""))

    return {
        "year": year,
        "gp": gp,
        "driver": driver,
        "lap_uid": lap_uid,
        "sample_in_lap": sample_in_lap,
    }
