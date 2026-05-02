"""Entrypoint Streamlit del dashboard de anomalias."""

import streamlit as st
import pandas as pd

from src.dashboard import components, copy as txt, data, selectors, styles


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
        page_title=txt.TITULO,
        page_icon="🏎",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    components.aplicar_css(styles.css())

    thresholds = _cargar_thresholds()
    scores = _cargar_anomaly_scores()
    anomaly_by_lap = _cargar_anomaly_by_lap()
    metrics = _cargar_model_metrics()
    metadata = _cargar_model_metadata()
    shap_summary = _cargar_shap_summary()

    kpis = data.calcular_kpis_globales(scores, thresholds, metadata)

    # === Cabecera ===
    components.cabecera(metadata, thresholds)
    components.kpis_hero(kpis, metrics, metadata)

    # === Filtros horizontales ===
    st.divider()
    context = selectors.filtros_horizontales(anomaly_by_lap, scores)
    lap_uid = context.get("lap_uid")
    sample_in_lap = context.get("sample_in_lap")

    if not lap_uid:
        components.empty_state(txt.EMPTY_NO_SCORES, txt.EMPTY_NO_SCORES_DETAIL)
        return

    lap_scores = scores.loc[scores["LapUID"].astype(str) == str(lap_uid)].copy()
    telemetry = _cargar_telemetria_vuelta(str(lap_uid))
    telemetry = data.unir_telemetria_con_scores(telemetry, lap_scores)

    telemetry_ref = data.cargar_telemetria_vuelta_referencia(str(lap_uid), anomaly_by_lap)
    if not telemetry_ref.empty:
        telemetry_ref = data.unir_telemetria_con_scores(telemetry_ref, scores)

    shap_local = (
        _cargar_shap_local(str(lap_uid), int(sample_in_lap))
        if sample_in_lap is not None
        else pd.DataFrame()
    )

    # === Zona A: mapa del circuito + score de la muestra ===
    st.divider()
    st.markdown(
        f'<div class="section-title">{txt.ZONA_A_TITULO}</div>'
        f'<div class="section-caption">{txt.ZONA_A_CAPTION}</div>',
        unsafe_allow_html=True,
    )
    col_circuit, col_score = st.columns([1.7, 1])
    with col_circuit:
        tab_mapa, tab_top = st.tabs(["Mapa del circuito", "Top vueltas anómalas"])
        with tab_mapa:
            components.panel_circuito(telemetry, sample_in_lap)
        with tab_top:
            components.panel_top_laps(anomaly_by_lap, scores, context)
    with col_score:
        components.panel_score(lap_scores, sample_in_lap, thresholds)

    # === Zona B: telemetría sincronizada ===
    st.divider()
    st.markdown(
        f'<div class="section-title">{txt.ZONA_C_TITULO_TELEMETRIA}</div>'
        f'<div class="section-caption">{txt.ZONA_C_CAPTION_TELEMETRIA}</div>',
        unsafe_allow_html=True,
    )
    components.panel_telemetria(telemetry, sample_in_lap, thresholds, telemetry_ref)

    # === Zona C: SHAP local + métricas del modelo ===
    st.divider()
    col_shap, col_metrics = st.columns([1.4, 1])
    with col_shap:
        st.markdown(
            f'<div class="section-title">{txt.ZONA_C_TITULO_SHAP}</div>'
            f'<div class="section-caption">{txt.ZONA_C_CAPTION_SHAP}</div>',
            unsafe_allow_html=True,
        )
        components.panel_explicabilidad(shap_local, shap_summary)
    with col_metrics:
        st.markdown(
            f'<div class="section-title">{txt.ZONA_C_TITULO_METRICAS}</div>'
            f'<div class="section-caption">{txt.ZONA_C_CAPTION_METRICAS}</div>',
            unsafe_allow_html=True,
        )
        components.panel_metricas(metrics, thresholds, scores, metadata)


if __name__ == "__main__":
    main()
