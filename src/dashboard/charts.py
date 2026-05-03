"""Figuras Plotly del dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.dashboard.styles import SEVERITY_COLORS, TOKENS


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _rgb_to_hex(r: int, g: int, b: int) -> str:
    return f"#{r:02x}{g:02x}{b:02x}"


def _interpolar_color(
    valor: float, min_val: float, max_val: float, color_bajo: str, color_alto: str
) -> str:
    if max_val == min_val:
        return color_bajo
    ratio = max(0.0, min(1.0, (valor - min_val) / (max_val - min_val)))
    rgb_bajo = _hex_to_rgb(color_bajo)
    rgb_alto = _hex_to_rgb(color_alto)
    rgb = tuple(
        int(rgb_bajo[i] + (rgb_alto[i] - rgb_bajo[i]) * ratio) for i in range(3)
    )
    return _rgb_to_hex(*rgb)


def _color_por_error(error_abs: float, min_err: float, max_err: float) -> str:
    """Mapea error absoluto a un color entre ok (verde) y danger (rojo)."""
    return _interpolar_color(
        error_abs, min_err, max_err, TOKENS["ok"], TOKENS["danger"]
    )


def _obtener_intervalos_anomalias(
    df: pd.DataFrame, x_col: str
) -> list[tuple[float, float]]:
    """Devuelve lista de (x0, x1) donde is_anomaly == True."""
    intervals = []
    in_anomaly = False
    start: float | None = None
    for _, row in df.iterrows():
        if row.get("is_anomaly") and not in_anomaly:
            start = float(row[x_col])
            in_anomaly = True
        elif not row.get("is_anomaly") and in_anomaly and start is not None:
            intervals.append((start, float(row[x_col])))
            in_anomaly = False
    if in_anomaly and start is not None:
        intervals.append((start, float(df.iloc[-1][x_col])))
    return intervals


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


def crear_gauge_score(
    score: float,
    threshold: float,
    warning_threshold: float | None,
    severity: str,
) -> go.Figure:
    """Gauge con aguja y bandas verde/amarillo/rojo para el anomaly score."""
    max_axis = max(threshold * 1.6, score * 1.15, threshold + 0.01)
    warning = warning_threshold if warning_threshold is not None else threshold * 0.7

    color_by_severity = {
        "normal": TOKENS["ok"],
        "warning": TOKENS["warning"],
        "high": TOKENS["danger"],
    }
    bar_color = color_by_severity.get(severity, TOKENS["text"])

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(score),
            number={
                "font": {"color": TOKENS["text"], "size": 38},
                "valueformat": ".3f",
            },
            gauge={
                "axis": {
                    "range": [0, max_axis],
                    "tickcolor": TOKENS["text_dim"],
                    "tickfont": {"color": TOKENS["text_dim"], "size": 10},
                },
                "bar": {"color": bar_color, "thickness": 0.25},
                "bgcolor": TOKENS["surface_2"],
                "borderwidth": 0,
                "steps": [
                    {"range": [0, warning], "color": "rgba(168, 216, 196, 0.18)"},
                    {
                        "range": [warning, threshold],
                        "color": "rgba(217, 164, 65, 0.20)",
                    },
                    {
                        "range": [threshold, max_axis],
                        "color": "rgba(179, 38, 30, 0.22)",
                    },
                ],
                "threshold": {
                    "line": {"color": TOKENS["text"], "width": 2},
                    "thickness": 0.85,
                    "value": float(threshold),
                },
            },
        )
    )
    return _aplicar_layout_base(fig, height=240)


def crear_mapa_circuito(
    telemetry: pd.DataFrame, selected_sample: int | None = None
) -> go.Figure:
    fig = go.Figure()
    if telemetry.empty or not {"X", "Y"} <= set(telemetry.columns):
        return _aplicar_layout_base(fig, height=560)

    plot_data = telemetry.dropna(subset=["X", "Y"]).copy()
    if plot_data.empty:
        return _aplicar_layout_base(fig, height=560)

    # Trace base: línea gris de toda la vuelta
    fig.add_trace(
        go.Scatter(
            x=plot_data["X"],
            y=plot_data["Y"],
            mode="lines",
            line={"color": TOKENS["surface_3"], "width": 9},
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # Puntos coloreados por error absoluto (heatmap continuo)
    if "prediction_error" in plot_data.columns:
        errors = plot_data["prediction_error"].abs()
        fig.add_trace(
            go.Scatter(
                x=plot_data["X"],
                y=plot_data["Y"],
                mode="markers",
                marker={
                    "size": 5,
                    "color": errors,
                    "colorscale": [
                        [0.0, TOKENS["ok"]],
                        [0.5, TOKENS["warning"]],
                        [1.0, TOKENS["danger"]],
                    ],
                    "showscale": True,
                    "colorbar": {
                        "title": {
                            "text": "│error│",
                            "font": {"color": TOKENS["text_muted"], "size": 11},
                        },
                        "tickfont": {"color": TOKENS["text_dim"], "size": 10},
                        "thickness": 8,
                        "len": 0.6,
                        "outlinewidth": 0,
                    },
                },
                hovertemplate="Error %{marker.color:.3f}<extra></extra>",
                showlegend=False,
            )
        )

    # Markers de severidad warning/high con tooltip
    _severity_cols = {
        "SampleInLap",
        "Distance",
        "prediction_error",
        "anomaly_score",
        "severity",
    }
    for severity, size, symbol in [
        ("warning", 11, "circle-open"),
        ("high", 14, "circle"),
    ]:
        subset = (
            plot_data.loc[plot_data.get("severity", pd.Series(dtype=str)) == severity]
            if "severity" in plot_data.columns
            else pd.DataFrame()
        )
        if subset.empty:
            continue
        has_custom = _severity_cols <= set(subset.columns)
        fig.add_trace(
            go.Scatter(
                x=subset["X"],
                y=subset["Y"],
                mode="markers",
                marker={
                    "size": size,
                    "color": SEVERITY_COLORS[severity],
                    "line": {"color": TOKENS["bg"], "width": 1.5},
                    "symbol": symbol,
                },
                name=severity,
                customdata=(
                    subset[list(_severity_cols)].fillna("").to_numpy()
                    if has_custom
                    else None
                ),
                hovertemplate=(
                    (
                        "Sample %{customdata[0]}<br>Distance %{customdata[1]}<br>"
                        "Error %{customdata[2]}<br>Score %{customdata[3]}<br>"
                        "Severity %{customdata[4]}<extra></extra>"
                    )
                    if has_custom
                    else None
                ),
            )
        )

    # Punto seleccionado en rojo F1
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
                        "size": 20,
                        "color": TOKENS["accent"],
                        "line": {"color": TOKENS["text"], "width": 2.5},
                    },
                    name="Seleccionada",
                    hoverinfo="skip",
                )
            )

    fig.update_xaxes(visible=False, scaleanchor="y", scaleratio=1)
    fig.update_yaxes(visible=False)
    fig.update_layout(
        dragmode=False,
        xaxis_fixedrange=True,
        yaxis_fixedrange=True,
        legend={
            "font": {"color": TOKENS["text_muted"], "size": 11},
            "bgcolor": "rgba(0,0,0,0)",
        },
    )
    return _aplicar_layout_base(fig, height=560)


def crear_grafico_telemetria(
    telemetry: pd.DataFrame,
    selected_sample: int | None = None,
    thresholds: dict | None = None,
    telemetry_referencia: pd.DataFrame | None = None,
) -> go.Figure:
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=(
            "Speed & RPM",
            "Throttle & Brake",
            "Prediction error",
            "Predicción vs realidad (y_true / y_hat)",
        ),
        specs=[[{"secondary_y": True}], [{}], [{}], [{}]],
        row_heights=[0.27, 0.20, 0.27, 0.26],
    )
    if telemetry.empty:
        return _aplicar_layout_base(fig, height=640)

    x_column = "Distance" if "Distance" in telemetry.columns else "SampleInLap"

    # Panel 1: Speed + RPM (dual y-axis)
    if "Speed" in telemetry.columns:
        fig.add_trace(
            go.Scattergl(
                x=telemetry[x_column],
                y=telemetry["Speed"],
                mode="lines",
                line={"color": TOKENS["cyan_muted"], "width": 1.8},
                name="Speed",
            ),
            row=1,
            col=1,
            secondary_y=False,
        )
    if "RPM" in telemetry.columns:
        fig.add_trace(
            go.Scattergl(
                x=telemetry[x_column],
                y=telemetry["RPM"],
                mode="lines",
                line={"color": TOKENS["text_muted"], "width": 1.0},
                name="RPM",
            ),
            row=1,
            col=1,
            secondary_y=True,
        )

    # Panel 2: Throttle + Brake
    if "Throttle" in telemetry.columns:
        fig.add_trace(
            go.Scattergl(
                x=telemetry[x_column],
                y=telemetry["Throttle"],
                mode="lines",
                line={"color": TOKENS["text"], "width": 1.4},
                name="Throttle",
            ),
            row=2,
            col=1,
        )
    if "Brake" in telemetry.columns:
        fig.add_trace(
            go.Scattergl(
                x=telemetry[x_column],
                y=telemetry["Brake"],
                mode="lines",
                line={"color": TOKENS["warning"], "width": 1.4},
                name="Brake",
            ),
            row=2,
            col=1,
        )

    # Panel 3: prediction_error solo (sin y_true/y_hat para no mezclar escalas)
    if "prediction_error" in telemetry.columns:
        fig.add_trace(
            go.Scattergl(
                x=telemetry[x_column],
                y=telemetry["prediction_error"],
                mode="lines",
                line={"color": TOKENS["danger"], "width": 1.8},
                name="Prediction error",
            ),
            row=3,
            col=1,
        )
    threshold = (thresholds or {}).get("threshold")
    if threshold is not None:
        t = float(threshold)
        fig.add_hline(y=t, row=3, col=1, line_dash="dot", line_color=TOKENS["warning"])
        fig.add_hline(y=-t, row=3, col=1, line_dash="dot", line_color=TOKENS["warning"])
        fig.add_hrect(
            y0=-t,
            y1=t,
            row=3,
            col=1,
            fillcolor=TOKENS["surface_3"],
            opacity=0.35,
            line_width=0,
        )
    fig.add_hline(y=0, row=3, col=1, line_color=TOKENS["text_dim"], opacity=0.45)

    # Panel 4: y_true vs y_hat (debug del modelo, escala propia)
    if "y_true" in telemetry.columns:
        fig.add_trace(
            go.Scattergl(
                x=telemetry[x_column],
                y=telemetry["y_true"],
                mode="lines",
                line={"color": TOKENS["text"], "width": 1.3},
                name="y_true (real)",
            ),
            row=4,
            col=1,
        )
    if "y_hat" in telemetry.columns:
        fig.add_trace(
            go.Scattergl(
                x=telemetry[x_column],
                y=telemetry["y_hat"],
                mode="lines",
                line={"color": TOKENS["ok"], "width": 1.3, "dash": "dot"},
                name="y_hat (predicho)",
            ),
            row=4,
            col=1,
        )

    # Anomaly shading en paneles 1, 2, 3
    intervals = _obtener_intervalos_anomalias(telemetry, x_column)
    for x0, x1 in intervals:
        for r in (1, 2, 3):
            fig.add_vrect(
                x0=x0,
                x1=x1,
                row=r,
                col=1,
                fillcolor=TOKENS["danger"],
                opacity=0.08,
                line_width=0,
            )

    # Reference lap overlay en paneles 1 y 2
    if telemetry_referencia is not None and not telemetry_referencia.empty:
        ref_x = (
            telemetry_referencia[x_column]
            if x_column in telemetry_referencia.columns
            else telemetry_referencia.get("SampleInLap")
        )
        for col_name, row_num in [("Speed", 1), ("Throttle", 2), ("Brake", 2)]:
            if col_name in telemetry_referencia.columns and ref_x is not None:
                fig.add_trace(
                    go.Scattergl(
                        x=ref_x,
                        y=telemetry_referencia[col_name],
                        mode="lines",
                        line={"color": TOKENS["text_dim"], "width": 1.0, "dash": "dot"},
                        name=f"Ref {col_name}",
                        opacity=0.35,
                        showlegend=False,
                    ),
                    row=row_num,
                    col=1,
                )

    # Cursor de muestra seleccionada en los 4 paneles
    if selected_sample is not None and "SampleInLap" in telemetry.columns:
        selected = telemetry.loc[
            telemetry["SampleInLap"].astype(int) == int(selected_sample)
        ]
        if not selected.empty:
            selected_x = selected.iloc[0][x_column]
            for r in (1, 2, 3, 4):
                fig.add_vline(
                    x=selected_x,
                    row=r,
                    col=1,
                    line_color=TOKENS["accent"],
                    line_dash="dot",
                    line_width=1.5,
                )

    fig.update_xaxes(
        title_text="Distance (m)" if x_column == "Distance" else "Sample in lap",
        gridcolor=TOKENS["surface_3"],
        zeroline=False,
    )
    fig.update_yaxes(gridcolor=TOKENS["surface_3"], zeroline=False)
    return _aplicar_layout_base(fig, height=640)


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


def crear_barra_sectores(
    telemetry: pd.DataFrame, selected_sample: int | None = None
) -> go.Figure:
    """Barra horizontal S1/S2/S3 con indicador de posicion."""
    fig = go.Figure()
    if telemetry.empty or "Distance" not in telemetry.columns:
        fig.update_layout(margin={"l": 0, "r": 0, "t": 0, "b": 0}, height=30)
        return fig

    dist = telemetry["Distance"]
    d_min = dist.min()
    d_max = dist.max()
    if pd.isna(d_min) or pd.isna(d_max) or d_max == d_min:
        fig.update_layout(margin={"l": 0, "r": 0, "t": 0, "b": 0}, height=30)
        return fig

    # Terciles de distancia para sectores
    t1 = d_min + (d_max - d_min) / 3
    t2 = d_min + 2 * (d_max - d_min) / 3

    sectors = [
        ("S1", d_min, t1),
        ("S2", t1, t2),
        ("S3", t2, d_max),
    ]

    for label, s0, s1 in sectors:
        fig.add_trace(
            go.Scatter(
                x=[s0, s1],
                y=[0, 0],
                mode="lines",
                line={"color": TOKENS["surface_3"], "width": 14},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        mid = (s0 + s1) / 2
        fig.add_annotation(
            x=mid,
            y=0,
            text=label,
            showarrow=False,
            font={
                "color": TOKENS["text_dim"],
                "size": 10,
                "family": "Inter, system-ui, sans-serif",
            },
        )

    # Indicador de posicion seleccionada
    if selected_sample is not None and "SampleInLap" in telemetry.columns:
        selected = telemetry.loc[
            telemetry["SampleInLap"].astype(int) == int(selected_sample)
        ]
        if not selected.empty:
            sel_dist = selected.iloc[0]["Distance"]
            fig.add_vline(
                x=sel_dist,
                line_color=TOKENS["danger"],
                line_width=2,
            )

    fig.update_xaxes(
        range=[d_min, d_max],
        visible=False,
        fixedrange=True,
    )
    fig.update_yaxes(visible=False, fixedrange=True)
    fig.update_layout(
        dragmode=False,
        margin={"l": 0, "r": 0, "t": 4, "b": 4},
        height=30,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig
