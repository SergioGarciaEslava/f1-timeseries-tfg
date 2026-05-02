"""Figuras Plotly del dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.dashboard.styles import SEVERITY_COLORS, TOKENS


def _aplicar_layout_base(fig: go.Figure, height: int | None = None) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": TOKENS["text_muted"], "family": "Inter, system-ui, sans-serif"},
        margin={"l": 12, "r": 12, "t": 24, "b": 12},
        hoverlabel={
            "bgcolor": TOKENS["surface_2"],
            "font_color": TOKENS["text"],
            "bordercolor": TOKENS["border_strong"],
        },
        height=height,
    )
    return fig


def crear_mapa_circuito(
    telemetry: pd.DataFrame, selected_sample: int | None = None
) -> go.Figure:
    fig = go.Figure()
    if telemetry.empty or not {"X", "Y"} <= set(telemetry.columns):
        return _aplicar_layout_base(fig, height=460)

    plot_data = telemetry.dropna(subset=["X", "Y"]).copy()
    fig.add_trace(
        go.Scattergl(
            x=plot_data["X"],
            y=plot_data["Y"],
            mode="lines",
            line={"color": TOKENS["text_dim"], "width": 2},
            opacity=0.45,
            name="Lap trace",
            hoverinfo="skip",
        )
    )

    for severity in ["warning", "high"]:
        subset = plot_data.loc[plot_data.get("severity", "") == severity]
        if subset.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=subset["X"],
                y=subset["Y"],
                mode="markers",
                marker={
                    "size": 9 if severity == "warning" else 11,
                    "color": SEVERITY_COLORS[severity],
                    "line": {"color": TOKENS["bg"], "width": 1},
                },
                name=severity,
                customdata=(
                    subset[
                        [
                            "SampleInLap",
                            "Distance",
                            "prediction_error",
                            "anomaly_score",
                            "severity",
                        ]
                    ]
                    .fillna("")
                    .to_numpy()
                    if {
                        "SampleInLap",
                        "Distance",
                        "prediction_error",
                        "anomaly_score",
                        "severity",
                    }
                    <= set(subset.columns)
                    else None
                ),
                hovertemplate=(
                    "Sample %{customdata[0]}<br>"
                    "Distance %{customdata[1]}<br>"
                    "Error %{customdata[2]}<br>"
                    "Score %{customdata[3]}<br>"
                    "Severity %{customdata[4]}<extra></extra>"
                ),
            )
        )

    if selected_sample is not None and "SampleInLap" in plot_data.columns:
        selected = plot_data.loc[
            plot_data["SampleInLap"].astype(int) == int(selected_sample)
        ]
        if not selected.empty:
            fig.add_trace(
                go.Scatter(
                    x=selected["X"],
                    y=selected["Y"],
                    mode="markers",
                    marker={
                        "size": 16,
                        "color": TOKENS["danger"],
                        "line": {"color": TOKENS["text"], "width": 2},
                    },
                    name="Selected",
                    hoverinfo="skip",
                )
            )

    fig.update_xaxes(visible=False, scaleanchor="y", scaleratio=1)
    fig.update_yaxes(visible=False)
    return _aplicar_layout_base(fig, height=460)


def crear_grafico_telemetria(
    telemetry: pd.DataFrame,
    selected_sample: int | None = None,
    thresholds: dict | None = None,
) -> go.Figure:
    fig = make_subplots(
        rows=5,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035,
        subplot_titles=("Speed", "Throttle", "Brake", "RPM", "Prediction error"),
    )
    if telemetry.empty:
        return _aplicar_layout_base(fig, height=380)

    x_column = "Distance" if "Distance" in telemetry.columns else "SampleInLap"
    series = [
        ("Speed", TOKENS["cyan_muted"]),
        ("Throttle", TOKENS["text"]),
        ("Brake", TOKENS["warning"]),
        ("RPM", TOKENS["text_muted"]),
        ("prediction_error", TOKENS["danger"]),
    ]
    for row, (column, color) in enumerate(series, start=1):
        if column not in telemetry.columns:
            continue
        fig.add_trace(
            go.Scattergl(
                x=telemetry[x_column],
                y=telemetry[column],
                mode="lines",
                line={"color": color, "width": 1.8},
                name=column,
            ),
            row=row,
            col=1,
        )

    threshold = (thresholds or {}).get("threshold")
    if threshold is not None:
        fig.add_hline(
            y=float(threshold),
            row=5,
            col=1,
            line_dash="dot",
            line_color=TOKENS["warning"],
        )
        fig.add_hline(
            y=-float(threshold),
            row=5,
            col=1,
            line_dash="dot",
            line_color=TOKENS["warning"],
        )
    fig.add_hline(y=0, row=5, col=1, line_color=TOKENS["text_dim"], opacity=0.45)

    if selected_sample is not None and "SampleInLap" in telemetry.columns:
        selected = telemetry.loc[
            telemetry["SampleInLap"].astype(int) == int(selected_sample)
        ]
        if not selected.empty:
            selected_x = selected.iloc[0][x_column]
            fig.add_vline(x=selected_x, line_color=TOKENS["text_dim"], line_dash="dot")

    fig.update_xaxes(gridcolor=TOKENS["surface_3"], zeroline=False)
    fig.update_yaxes(gridcolor=TOKENS["surface_3"], zeroline=False)
    return _aplicar_layout_base(fig, height=420)


def crear_grafico_shap_local(shap_values: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if shap_values.empty:
        return _aplicar_layout_base(fig, height=260)

    data = shap_values.sort_values("abs_shap_value", ascending=True)
    colors = [
        TOKENS["explain"] if value >= 0 else TOKENS["cyan_muted"]
        for value in data["shap_value"]
    ]
    fig.add_trace(
        go.Bar(
            x=data["shap_value"],
            y=data["feature"],
            orientation="h",
            marker={"color": colors},
            customdata=(
                data[["raw_feature_value"]].fillna("").to_numpy()
                if "raw_feature_value" in data.columns
                else None
            ),
            hovertemplate=(
                "%{y}<br>SHAP %{x:.4f}<br>" "Raw value %{customdata[0]}<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(
        gridcolor=TOKENS["surface_3"], zerolinecolor=TOKENS["border_strong"]
    )
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return _aplicar_layout_base(fig, height=260)
