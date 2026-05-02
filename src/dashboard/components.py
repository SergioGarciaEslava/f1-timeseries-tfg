"""Componentes Streamlit del dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard import charts


def aplicar_css(css: str) -> None:
    st.markdown(css, unsafe_allow_html=True)


def empty_state(title: str, detail: str) -> None:
    st.markdown(
        f'<div class="empty-state"><strong>{title}</strong><br>{detail}</div>',
        unsafe_allow_html=True,
    )


def header(context: dict, metadata: dict, thresholds: dict) -> None:
    model_name = (
        metadata.get("best_model_name") or thresholds.get("model_name") or "unknown"
    )
    title = "F1 Anomaly Intelligence"
    caption = (
        f'{context.get("year", "-")} / {context.get("gp", "-")} / '
        f'{context.get("driver", "-")} / model {model_name}'
    )
    st.markdown(
        f"""
        <div class="f1-header">
          <h1 class="f1-title">{title}</h1>
          <div class="f1-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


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
        ("RMSE", _format_number(row.get("RMSE"))),
        ("MAE", _format_number(row.get("MAE"))),
        ("Anomaly rate", f"{anomaly_rate:.2%}"),
    ]
    for col, (label, value) in zip(cols, metric_values):
        with col:
            st.markdown(
                f'<div class="metric-number">{value}</div><div class="metric-label">{label}</div>',
                unsafe_allow_html=True,
            )
    st.dataframe(metrics.sort_values("RMSE"), use_container_width=True, hide_index=True)


def panel_explicabilidad(shap_values: pd.DataFrame, shap_summary: dict) -> None:
    st.markdown(
        '<div class="panel-title">SHAP local explanation</div>', unsafe_allow_html=True
    )
    if not shap_summary:
        empty_state(
            "No SHAP artifacts found.",
            "Run the explainability phase to inspect local feature contributions.",
        )
        return
    if shap_summary.get("status") == "skipped":
        empty_state(
            "SHAP was skipped.",
            shap_summary.get("notes", "The active model was not supported."),
        )
        return
    if shap_values.empty:
        empty_state(
            "No SHAP values stored for this sample.",
            "Only the top anomalies are explained.",
        )
        return

    top_features = (
        shap_values.sort_values("abs_shap_value", ascending=False)
        .head(3)["feature"]
        .tolist()
    )
    if top_features:
        st.caption("Mainly explained by " + ", ".join(top_features) + ".")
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
    st.markdown(
        '<div class="panel-title">Synchronized telemetry</div>', unsafe_allow_html=True
    )
    if telemetry.empty:
        empty_state("No telemetry found.", "Run the dataset build phase first.")
        return
    st.plotly_chart(
        charts.crear_grafico_telemetria(
            telemetry, sample_in_lap, thresholds, telemetry_referencia
        ),
        use_container_width=True,
        config={"displayModeBar": False},
    )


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
