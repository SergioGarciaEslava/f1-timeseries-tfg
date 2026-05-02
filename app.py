"""Entrypoint Streamlit del dashboard de anomalias."""

import streamlit as st
import pandas as pd

from src.dashboard import components, data, selectors, styles


@st.cache_data(show_spinner=False)
def _cargar_anomaly_scores():
    return data.cargar_anomaly_scores()


@st.cache_data(show_spinner=False)
def _cargar_anomaly_by_lap():
    return data.cargar_anomaly_by_lap()


@st.cache_data(show_spinner=False)
def _cargar_thresholds():
    return data.cargar_thresholds()


@st.cache_data(show_spinner=False)
def _cargar_model_metrics():
    return data.cargar_model_metrics()


@st.cache_data(show_spinner=False)
def _cargar_model_metadata():
    return data.cargar_model_metadata()


@st.cache_data(show_spinner=False)
def _cargar_shap_summary():
    return data.cargar_shap_summary()


@st.cache_data(show_spinner=False)
def _cargar_telemetria_vuelta(lap_uid: str):
    return data.cargar_telemetria_vuelta(lap_uid)


@st.cache_data(show_spinner=False)
def _cargar_shap_local(lap_uid: str, sample_in_lap: int):
    return data.cargar_shap_local(lap_uid, sample_in_lap)


def main() -> None:
    st.set_page_config(
        page_title="F1 Anomaly Intelligence",
        page_icon="F1",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    components.aplicar_css(styles.css())

    thresholds = _cargar_thresholds()
    scores = _cargar_anomaly_scores()
    anomaly_by_lap = _cargar_anomaly_by_lap()
    metrics = _cargar_model_metrics()
    metadata = _cargar_model_metadata()
    shap_summary = _cargar_shap_summary()

    # KPIs globales para sidebar
    kpis = data.calcular_kpis_globales(scores, thresholds, metadata)

    st.sidebar.title("Filters")
    context = selectors.seleccionar_contexto(anomaly_by_lap, scores, kpis=kpis)
    components.header(context, metadata, thresholds)

    lap_uid = context.get("lap_uid")
    sample_in_lap = context.get("sample_in_lap")
    if not lap_uid:
        components.empty_state(
            "No anomaly scores found.",
            "Run the training phase with anomaly detection enabled.",
        )
        return

    lap_scores = scores.loc[scores["LapUID"].astype(str) == str(lap_uid)].copy()
    telemetry = _cargar_telemetria_vuelta(str(lap_uid))
    telemetry = data.unir_telemetria_con_scores(telemetry, lap_scores)

    # Cargar vuelta de referencia
    telemetry_ref = data.cargar_telemetria_vuelta_referencia(
        str(lap_uid), anomaly_by_lap
    )
    if not telemetry_ref.empty:
        telemetry_ref = data.unir_telemetria_con_scores(telemetry_ref, scores)

    shap_local = (
        _cargar_shap_local(str(lap_uid), int(sample_in_lap))
        if sample_in_lap is not None
        else pd.DataFrame()
    )

    center_col, right_col = st.columns([2.4, 1])
    with center_col:
        with st.container():
            components.panel_circuito(telemetry, sample_in_lap)
    with right_col:
        with st.container():
            components.panel_anomalia(lap_scores, sample_in_lap, thresholds)
        with st.container():
            components.panel_explicabilidad(shap_local, shap_summary)
        with st.container():
            components.panel_metricas(metrics, thresholds, scores, metadata)

    components.panel_telemetria(telemetry, sample_in_lap, thresholds, telemetry_ref)


if __name__ == "__main__":
    main()
