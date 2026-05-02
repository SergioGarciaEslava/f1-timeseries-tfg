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


def seleccionar_contexto(
    anomaly_by_lap: pd.DataFrame,
    scores: pd.DataFrame,
    kpis: dict | None = None,
) -> dict:
    """Renderiza sidebar con KPIs, filtros compactos y top anomalous laps."""
    if anomaly_by_lap.empty:
        return {"lap_uid": None, "sample_in_lap": None}

    default_lap_uid = seleccionar_vuelta_por_defecto(anomaly_by_lap)
    st.session_state.setdefault("lap_uid", default_lap_uid)

    # KPIs globales
    if kpis:
        st.sidebar.markdown(
            '<div class="sidebar-kpi">'
            f'<div class="sidebar-kpi-value">{kpis.get("total_anomalies", 0)}</div>'
            '<div class="sidebar-kpi-label">Anomalies</div></div>',
            unsafe_allow_html=True,
        )
        st.sidebar.markdown(
            '<div class="sidebar-kpi">'
            f'<div class="sidebar-kpi-value">{kpis.get("anomaly_rate", 0.0):.2%}</div>'
            '<div class="sidebar-kpi-label">Anomaly rate</div></div>',
            unsafe_allow_html=True,
        )
        st.sidebar.markdown(
            '<div class="sidebar-kpi">'
            f'<div class="sidebar-kpi-value">{kpis.get("model_name", "unknown")}</div>'
            '<div class="sidebar-kpi-label">Model</div></div>',
            unsafe_allow_html=True,
        )
        st.sidebar.markdown(
            '<div class="sidebar-kpi">'
            f'<div class="sidebar-kpi-value">{kpis.get("threshold", 0.0):.3f}</div>'
            '<div class="sidebar-kpi-label">Threshold</div></div>',
            unsafe_allow_html=True,
        )

    # Filtros compactos
    years = sorted(anomaly_by_lap["Year"].dropna().unique().tolist())
    col1, col2 = st.sidebar.columns(2)
    with col1:
        year = _selectbox("Year", years, "year")
    filtered = (
        anomaly_by_lap.loc[anomaly_by_lap["Year"] == year] if year else anomaly_by_lap
    )
    gps = sorted(filtered["GP"].dropna().unique().tolist())
    with col2:
        gp = _selectbox("GP", gps, "gp")
    filtered = filtered.loc[filtered["GP"] == gp] if gp else filtered

    col3, col4 = st.sidebar.columns(2)
    drivers = sorted(filtered["Driver"].dropna().unique().tolist())
    with col3:
        driver = _selectbox("Driver", drivers, "driver")
    filtered = filtered.loc[filtered["Driver"] == driver] if driver else filtered

    lap_options = filtered.sort_values("max_anomaly_score", ascending=False)[
        ["LapUID", "LapNumber", "max_anomaly_score"]
    ]
    lap_labels = {
        row.LapUID: f"L{row.LapNumber} sc{row.max_anomaly_score:.2f}"
        for row in lap_options.itertuples()
    }
    with col4:
        lap_uid = _selectbox("Lap", list(lap_labels.keys()), "lap_uid")
    if lap_uid:
        st.sidebar.caption(lap_labels.get(lap_uid, ""))

    # Top anomalous laps list (clickable via dataframe selection)
    from src.dashboard.data import obtener_top_anomalous_laps

    top_laps = obtener_top_anomalous_laps(anomaly_by_lap, year, gp, driver, n=10)
    if not top_laps.empty and "LapUID" in top_laps.columns:
        st.sidebar.markdown(
            '<div class="top-laps-header">Top anomalous laps</div>',
            unsafe_allow_html=True,
        )
        display_df = top_laps.copy()
        if "max_anomaly_score" in display_df.columns:
            display_df["max_anomaly_score"] = display_df["max_anomaly_score"].round(3)
        event = st.sidebar.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
        )
        if event and event.selection and event.selection.rows:
            selected_idx = event.selection.rows[0]
            selected_lap_uid = str(display_df.iloc[selected_idx]["LapUID"])
            st.session_state["lap_uid"] = selected_lap_uid
            # Jump to top anomaly of that lap
            lap_scores = scores.loc[scores["LapUID"].astype(str) == selected_lap_uid]
            if not lap_scores.empty and "SampleInLap" in lap_scores.columns:
                top_sample = lap_scores.sort_values(
                    "anomaly_score", ascending=False
                ).iloc[0]["SampleInLap"]
                st.session_state["sample_in_lap"] = int(top_sample)
            lap_uid = selected_lap_uid

    # Anomaly index selector
    lap_scores = scores.loc[scores["LapUID"].astype(str) == str(lap_uid)].copy()
    lap_scores = lap_scores.sort_values("anomaly_score", ascending=False)
    sample_options = lap_scores["SampleInLap"].dropna().astype(int).tolist()
    sample_labels = {
        int(row.SampleInLap): (
            f"#{idx} s{int(row.SampleInLap)} sc{row.anomaly_score:.2f}"
        )
        for idx, row in enumerate(lap_scores.itertuples(), start=1)
    }
    sample_in_lap = _selectbox("Anomaly", sample_options, "sample_in_lap")
    if sample_in_lap is not None:
        st.sidebar.caption(sample_labels.get(int(sample_in_lap), ""))

    return {
        "year": year,
        "gp": gp,
        "driver": driver,
        "lap_uid": lap_uid,
        "sample_in_lap": sample_in_lap,
    }
