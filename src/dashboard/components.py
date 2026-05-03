"""Componentes Streamlit del dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard import charts


def aplicar_css(css: str) -> None:
    st.markdown(css, unsafe_allow_html=True)


def tooltip_label(label: str, glossary_key: str) -> str:
    """Label con icono ⓘ que muestra la definición del glosario al hacer hover."""
    from src.dashboard import copy as txt

    explanation = txt.GLOSARIO.get(glossary_key, "").replace('"', "&quot;")
    return (
        f'{label} <span title="{explanation}" '
        f'class="accent" style="font-size:11px;cursor:help;">ⓘ</span>'
    )


def empty_state(title: str, detail: str) -> None:
    st.markdown(
        f'<div class="empty-state"><strong>{title}</strong><br>{detail}</div>',
        unsafe_allow_html=True,
    )


def cabecera(metadata: dict, thresholds: dict) -> None:
    from src.dashboard import copy as txt

    model_name = (
        metadata.get("best_model_name") or thresholds.get("model_name") or "unknown"
    )
    st.markdown(
        f"""
        <div class="f1-header">
          <h1 class="f1-title">{txt.TITULO}</h1>
          <div class="f1-caption">{txt.SUBTITULO} · modelo activo: <span class="accent">{model_name}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpis_hero(kpis: dict, metrics: pd.DataFrame, metadata: dict) -> None:
    from src.dashboard import copy as txt

    model_name = kpis.get("model_name", "unknown")
    rmse = "-"
    if not metrics.empty:
        active = metrics.loc[metrics["model"] == model_name]
        if not active.empty:
            rmse = f"{float(active.iloc[0]['RMSE']):.3f}"

    cols = st.columns(3)
    items = [
        (f"{kpis.get('total_samples', 0):,}", txt.KPI_VUELTAS),
        (
            f"{kpis.get('anomaly_rate', 0.0):.2%}",
            tooltip_label(txt.KPI_TASA, "anomaly_score"),
        ),
        (f"{model_name}  ·  RMSE {rmse}", tooltip_label(txt.KPI_MODELO, "RMSE")),
    ]
    for col, (value, label) in zip(cols, items):
        with col:
            st.markdown(
                f'<div class="kpi-hero">{value}</div>'
                f'<div class="kpi-hero-label">{label}</div>',
                unsafe_allow_html=True,
            )


def panel_score(
    scores: pd.DataFrame, sample_in_lap: int | None, thresholds: dict
) -> None:
    """Gauge de anomaly score + 3 KPIs compactos de la muestra seleccionada."""
    if scores.empty or sample_in_lap is None:
        empty_state(
            "Sin muestra seleccionada", "Selecciona una anomalía en los filtros."
        )
        return
    selected = scores.loc[scores["SampleInLap"].astype(int) == int(sample_in_lap)]
    if selected.empty:
        empty_state("Sin score", "Esta muestra no tiene anomaly score.")
        return

    row = selected.iloc[0]
    threshold = row.get("threshold")
    if pd.isna(threshold):
        threshold = thresholds.get("threshold")
    warning = row.get("visual_warning_threshold")
    if pd.isna(warning):
        warning = thresholds.get("visual_warning_threshold")
    severity = str(row.get("severity") or "normal").lower()
    score = float(row.get("anomaly_score") or 0.0)
    t = float(threshold or 0.01)

    st.plotly_chart(
        charts.crear_gauge_score(score, t, warning, severity),
        use_container_width=True,
        config={"displayModeBar": False},
    )
    st.markdown(
        f'<div style="text-align:center;margin-top:-0.5rem;">{severity_badge(severity)}</div>',
        unsafe_allow_html=True,
    )
    st.markdown("<div style='margin-top:0.75rem'></div>", unsafe_allow_html=True)

    # 3 KPIs compactos: prediction_error, y_true, y_hat
    sub = st.columns(3)
    items = [
        (
            _format_signed(row.get("prediction_error")),
            tooltip_label("prediction_error", "prediction_error"),
        ),
        (_format_number(row.get("y_true")), tooltip_label("y_true", "y_true")),
        (_format_number(row.get("y_hat")), tooltip_label("y_hat", "y_hat")),
    ]
    for col, (value, label) in zip(sub, items):
        with col:
            st.markdown(
                f'<div style="text-align:center;">'
                f'<div class="metric-number">{value}</div>'
                f'<div class="metric-label">{label}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )


# Alias para compatibilidad
def header(context: dict, metadata: dict, thresholds: dict) -> None:
    cabecera(metadata, thresholds)


def severity_badge(severity: str | None) -> str:
    value = str(severity or "normal").lower()
    if value not in {"normal", "warning", "high"}:
        value = "normal"
    return f'<span class="badge badge-{value}">{value}</span>'


def panel_anomalia(
    scores: pd.DataFrame, sample_in_lap: int | None, thresholds: dict
) -> None:
    st.markdown(
        '<div class="panel-title">Selected anomaly</div>', unsafe_allow_html=True
    )
    if scores.empty or sample_in_lap is None:
        empty_state("No anomaly selected.", "Select a lap and sample in the sidebar.")
        return

    selected = scores.loc[scores["SampleInLap"].astype(int) == int(sample_in_lap)]
    if selected.empty:
        empty_state("No score found.", "The selected sample has no anomaly score.")
        return

    row = selected.iloc[0]
    threshold = row.get("threshold")
    if pd.isna(threshold):
        threshold = thresholds.get("threshold")
    warning = row.get("visual_warning_threshold")
    if pd.isna(warning):
        warning = thresholds.get("visual_warning_threshold")

    values = [
        ("Sample", row.get("SampleInLap")),
        ("Distance", _format_number(row.get("Distance"))),
        ("Severity", severity_badge(row.get("severity"))),
        ("Actual next-second distance", _format_number(row.get("y_true"))),
        ("Predicted next-second distance", _format_number(row.get("y_hat"))),
        ("Prediction error", _format_signed(row.get("prediction_error"))),
        ("Absolute score", _format_number(row.get("anomaly_score"))),
        ("Threshold", _format_number(threshold)),
        ("Visual warning threshold", _format_number(warning)),
    ]
    for label, value in values:
        st.markdown(
            f'<div class="row-kv"><span>{label}</span><span>{value}</span></div>',
            unsafe_allow_html=True,
        )


def panel_metricas(
    metrics: pd.DataFrame, thresholds: dict, scores: pd.DataFrame, metadata: dict
) -> None:
    st.markdown('<div class="panel-title">Model metrics</div>', unsafe_allow_html=True)
    if metrics.empty:
        empty_state("No model metrics found.", "Run the training phase first.")
        return

    model_name = metadata.get("best_model_name") or thresholds.get("model_name")
    active = (
        metrics.loc[metrics["model"] == model_name] if model_name else metrics.head(1)
    )
    if active.empty:
        active = metrics.sort_values("RMSE").head(1)
    row = active.iloc[0]
    anomaly_count = int(
        scores.get("is_anomaly", pd.Series(dtype=bool)).fillna(False).sum()
    )
    anomaly_rate = anomaly_count / len(scores) if len(scores) else 0

    cols = st.columns(3)
    metric_values = [
        (tooltip_label("RMSE", "RMSE"), _format_number(row.get("RMSE"))),
        (tooltip_label("MAE", "MAE"), _format_number(row.get("MAE"))),
        (tooltip_label("Tasa anomalías", "anomaly_score"), f"{anomaly_rate:.2%}"),
    ]
    for col, (label, value) in zip(cols, metric_values):
        with col:
            st.markdown(
                f'<div class="metric-number">{value}</div><div class="metric-label">{label}</div>',
                unsafe_allow_html=True,
            )
    st.dataframe(metrics.sort_values("RMSE"), use_container_width=True, hide_index=True)


def panel_explicabilidad(shap_values: pd.DataFrame, shap_summary: dict) -> None:
    from src.dashboard import copy as txt

    if not shap_summary:
        empty_state(txt.EMPTY_NO_SHAP, "Ejecuta la fase de explicabilidad.")
        return
    if shap_summary.get("status") == "skipped":
        empty_state(
            "SHAP omitido.",
            shap_summary.get("notes", "El modelo activo no tiene soporte SHAP."),
        )
        return
    if shap_values.empty:
        empty_state(txt.EMPTY_NO_SHAP, txt.EMPTY_NO_SHAP_DETAIL)
        return

    top_features = (
        shap_values.sort_values("abs_shap_value", ascending=False)
        .head(3)["feature"]
        .tolist()
    )
    if top_features:
        label = tooltip_label("Explicado principalmente por", "SHAP")
        st.markdown(
            f'<div class="section-caption">{label}: {", ".join(top_features)}.</div>',
            unsafe_allow_html=True,
        )
    st.plotly_chart(
        charts.crear_grafico_shap_local(shap_values), use_container_width=True
    )


def panel_circuito(telemetry: pd.DataFrame, sample_in_lap: int | None) -> None:
    st.markdown(
        '<div class="panel-title">Circuit anomaly map</div>', unsafe_allow_html=True
    )
    if telemetry.empty:
        empty_state("No telemetry found.", "Run the dataset build phase first.")
        return
    if not {"X", "Y"} <= set(telemetry.columns) or telemetry[["X", "Y"]].dropna().empty:
        empty_state(
            "No telemetry coordinates available for this lap.",
            "Telemetry charts remain available.",
        )
        return
    st.plotly_chart(
        charts.crear_mapa_circuito(telemetry, sample_in_lap),
        use_container_width=True,
        config={"displayModeBar": False},
    )
    # Barra de sectores
    st.plotly_chart(
        charts.crear_barra_sectores(telemetry, sample_in_lap),
        use_container_width=True,
        config={"displayModeBar": False},
    )


def panel_telemetria(
    telemetry: pd.DataFrame,
    sample_in_lap: int | None,
    thresholds: dict,
    telemetry_referencia: pd.DataFrame | None = None,
) -> None:
    if telemetry.empty:
        empty_state(
            "No hay telemetría.", "Ejecuta la fase de construcción del dataset."
        )
        return
    st.plotly_chart(
        charts.crear_grafico_telemetria(
            telemetry, sample_in_lap, thresholds, telemetry_referencia
        ),
        use_container_width=True,
        config={"displayModeBar": False},
    )


def panel_top_laps(
    anomaly_by_lap: pd.DataFrame,
    scores: pd.DataFrame,
    context: dict,
) -> None:
    from src.dashboard.data import obtener_top_anomalous_laps

    year = context.get("year")
    gp = context.get("gp")
    driver = context.get("driver")
    top = obtener_top_anomalous_laps(anomaly_by_lap, year, gp, driver, n=10)
    if top.empty:
        empty_state("Sin vueltas anómalas", "Cambia los filtros.")
        return

    display = top.copy()
    if "max_anomaly_score" in display.columns:
        display["max_anomaly_score"] = display["max_anomaly_score"].round(3)

    event = st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
    )
    if event and event.selection and event.selection.rows:
        idx = event.selection.rows[0]
        selected_lap_uid = str(display.iloc[idx]["LapUID"])
        st.session_state["lap_uid"] = selected_lap_uid
        lap_scores = scores.loc[scores["LapUID"].astype(str) == selected_lap_uid]
        if not lap_scores.empty and "SampleInLap" in lap_scores.columns:
            ordered = lap_scores.sort_values("anomaly_score", ascending=False)
            top_sample = int(ordered.iloc[0]["SampleInLap"])
            available_samples = lap_scores["SampleInLap"].dropna().astype(int).tolist()
            if top_sample in available_samples:
                st.session_state["sample_in_lap"] = top_sample
            else:
                st.session_state.pop("sample_in_lap", None)


def _format_number(value) -> str:
    if value is None or pd.isna(value):
        return "-"
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)


def _format_signed(value) -> str:
    if value is None or pd.isna(value):
        return "-"
    try:
        return f"{float(value):+.3f}"
    except (TypeError, ValueError):
        return str(value)
