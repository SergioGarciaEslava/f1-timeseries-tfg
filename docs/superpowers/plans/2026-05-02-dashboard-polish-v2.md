# Dashboard Polish V2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. **Note:** This plan is executed WITHOUT TDD per user request. Tests are updated after implementation, not written first.

**Goal:** Refactor the Streamlit dashboard to match the updated polish spec: larger static circuit with segment-colored prediction error, sector bar, 3-panel telemetry with Distance axis, anomaly shading, reference lap overlay, and an improved sidebar with global KPIs and clickable top-anomalous-laps list.

**Architecture:** Keep the existing modular structure (`app.py` + `src/dashboard/{data,selectors,components,charts,styles}.py`). Extend `data.py` with reference-lap loading and global KPI computation. Rewrite `charts.py` circuit and telemetry figures. Restructure `selectors.py` sidebar layout. Update `components.py`, `styles.py`, and `app.py` wiring. Finally update existing tests.

**Tech Stack:** Python, Streamlit 1.56.0, Plotly, pandas, pyarrow.

---

## File Map

| File | Responsibility | Action |
|---|---|---|
| `src/dashboard/styles.py` | CSS tokens and injection | Modify: add sidebar width, KPI styles, top-laps list styles, sector-bar styles |
| `src/dashboard/data.py` | Artifact loaders and transforms | Modify: add reference-lap loader, global KPI calculator, top-laps extractor |
| `src/dashboard/charts.py` | Plotly figures (pure functions) | Modify: rewrite circuit map and telemetry; add sector bar figure |
| `src/dashboard/selectors.py` | Streamlit sidebar widgets | Modify: restructure layout with KPIs, compact filters, top-anomalous-laps table |
| `src/dashboard/components.py` | Streamlit panel composition | Modify: adjust circuit/telemetry panels; add sector-bar component |
| `app.py` | Entrypoint, layout orchestration | Modify: wire reference lap, adjust column proportions, integrate new sidebar |
| `tests/test_dashboard_charts.py` | Chart unit tests | Modify: update assertions for new figure shapes |
| `tests/test_dashboard_data.py` | Data loader unit tests | Modify: add tests for new data helpers |

---

### Task 1: Update `src/dashboard/styles.py`

**Files:**
- Modify: `src/dashboard/styles.py`

- [ ] **Step 1: Add CSS rules for wide sidebar, KPIs, top-laps list, and sector bar**

Replace the existing `css()` function with the expanded version below. Keep the existing tokens and `SEVERITY_*` constants untouched.

```python
def css() -> str:
    """Devuelve CSS expandido para el dashboard polish v2."""
    return f"""
    <style>
    :root {{
      --bg: {TOKENS["bg"]};
      --surface: {TOKENS["surface"]};
      --surface-2: {TOKENS["surface_2"]};
      --surface-3: {TOKENS["surface_3"]};
      --border: {TOKENS["border"]};
      --border-strong: {TOKENS["border_strong"]};
      --text: {TOKENS["text"]};
      --text-muted: {TOKENS["text_muted"]};
      --text-dim: {TOKENS["text_dim"]};
      --danger: {TOKENS["danger"]};
      --warning: {TOKENS["warning"]};
      --ok: {TOKENS["ok"]};
      --explain: {TOKENS["explain"]};
      --cyan-muted: {TOKENS["cyan_muted"]};
    }}
    .stApp {{
      background: var(--bg);
      color: var(--text);
      font-family: Inter, Geist, Manrope, system-ui, sans-serif;
      font-feature-settings: "tnum" 1;
    }}
    section[data-testid="stSidebar"] {{
      background: var(--surface);
      border-right: 1px solid var(--border);
      min-width: 260px !important;
      max-width: 280px !important;
    }}
    .block-container {{
      padding-top: 1.4rem;
      padding-bottom: 2rem;
      max-width: 1600px;
    }}
    #MainMenu, footer, header[data-testid="stHeader"] {{
      visibility: hidden;
      height: 0;
    }}
    .f1-header {{
      border-bottom: 1px solid var(--border);
      margin-bottom: 1rem;
      padding-bottom: 0.75rem;
    }}
    .f1-title {{
      color: var(--text);
      font-size: 30px;
      font-weight: 500;
      margin: 0;
      letter-spacing: 0;
    }}
    .f1-caption {{
      color: var(--text-muted);
      font-size: 13px;
      margin-top: 0.2rem;
    }}
    .panel {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 1rem;
      margin-bottom: 1rem;
    }}
    .panel-title {{
      color: var(--text-muted);
      font-size: 13px;
      font-weight: 500;
      letter-spacing: 1.2px;
      text-transform: uppercase;
      margin-bottom: 0.75rem;
    }}
    .metric-number {{
      color: var(--text);
      font-size: 30px;
      font-weight: 500;
      line-height: 1.1;
    }}
    .metric-label {{
      color: var(--text-muted);
      font-size: 12px;
      margin-top: 0.25rem;
    }}
    .row-kv {{
      display: flex;
      justify-content: space-between;
      gap: 1rem;
      border-bottom: 1px solid var(--border);
      padding: 0.45rem 0;
      font-size: 14px;
    }}
    .row-kv span:first-child {{
      color: var(--text-muted);
    }}
    .row-kv span:last-child {{
      color: var(--text);
      text-align: right;
    }}
    .badge {{
      border: 1px solid currentColor;
      border-radius: 999px;
      display: inline-block;
      font-size: 12px;
      padding: 0.1rem 0.5rem;
      text-transform: uppercase;
    }}
    .badge-normal {{ color: var(--ok); }}
    .badge-warning {{ color: var(--warning); }}
    .badge-high {{ color: var(--danger); }}
    .empty-state {{
      color: var(--text-muted);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 1rem;
      text-align: center;
      background: var(--surface);
    }}
    .sidebar-kpi {{
      border-bottom: 1px solid var(--border);
      padding-bottom: 0.6rem;
      margin-bottom: 0.6rem;
    }}
    .sidebar-kpi-value {{
      color: var(--text);
      font-size: 20px;
      font-weight: 500;
      line-height: 1.2;
      font-feature-settings: "tnum" 1;
    }}
    .sidebar-kpi-label {{
      color: var(--text-dim);
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 1px;
    }}
    .top-laps-header {{
      color: var(--text-muted);
      font-size: 12px;
      font-weight: 500;
      letter-spacing: 1px;
      text-transform: uppercase;
      margin: 1rem 0 0.4rem 0;
      border-bottom: 1px solid var(--border);
      padding-bottom: 0.3rem;
    }}
    .sector-bar-container {{
      display: flex;
      height: 22px;
      border-radius: 4px;
      overflow: hidden;
      border: 1px solid var(--border);
      margin-top: 0.5rem;
      position: relative;
    }}
    .sector-bar-segment {{
      flex: 1;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 10px;
      color: var(--text-dim);
      text-transform: uppercase;
      letter-spacing: 1px;
      border-right: 1px solid var(--border);
    }}
    .sector-bar-segment:last-child {{
      border-right: none;
    }}
    .sector-bar-segment.active {{
      background: var(--surface-3);
      color: var(--text);
    }}
    .sector-indicator {{
      position: absolute;
      top: 0;
      bottom: 0;
      width: 2px;
      background: var(--danger);
      transform: translateX(-50%);
    }}
    </style>
    """
```

- [ ] **Step 2: Verify file syntax**

Run: `uv run python -c "from src.dashboard.styles import css; print(len(css()))"`
Expected: prints a number > 3000 (CSS string length)

---

### Task 2: Extend `src/dashboard/data.py`

**Files:**
- Modify: `src/dashboard/data.py`

- [ ] **Step 1: Add `cargar_telemetria_vuelta_referencia`**

Append the following function to `src/dashboard/data.py`, after the existing `cargar_telemetria_vuelta` function:

```python
def cargar_telemetria_vuelta_referencia(
    lap_uid: str,
    anomaly_by_lap: pd.DataFrame,
    paths: DashboardPaths = DEFAULT_PATHS,
) -> pd.DataFrame:
    """Carga telemetria de una vuelta 'normal' del mismo piloto/GP.

    La vuelta de referencia se define como la vuelta del mismo piloto en el
    mismo GP con menor mean_anomaly_score y max_severity == 'normal'.
    Si no existe una vuelta normal, devuelve DataFrame vacio.
    """
    if not lap_uid or anomaly_by_lap.empty:
        return pd.DataFrame(columns=TELEMETRY_COLUMNS)

    lap_info = anomaly_by_lap.loc[
        anomaly_by_lap["LapUID"].astype(str) == str(lap_uid)
    ]
    if lap_info.empty:
        return pd.DataFrame(columns=TELEMETRY_COLUMNS)

    row = lap_info.iloc[0]
    year = row.get("Year")
    gp = row.get("GP")
    driver = row.get("Driver")

    candidates = anomaly_by_lap.loc[
        (anomaly_by_lap["Year"] == year)
        & (anomaly_by_lap["GP"] == gp)
        & (anomaly_by_lap["Driver"] == driver)
        & (anomaly_by_lap["LapUID"].astype(str) != str(lap_uid))
    ].copy()

    if candidates.empty:
        return pd.DataFrame(columns=TELEMETRY_COLUMNS)

    # Preferir vuelta con max_severity == 'normal', luego menor mean_anomaly_score
    severity_rank = {"normal": 0, "warning": 1, "high": 2}
    candidates["_severity_rank"] = candidates["max_severity"].map(
        severity_rank
    ).fillna(2)
    candidates = candidates.sort_values(
        ["_severity_rank", "mean_anomaly_score"], ascending=[True, True]
    )

    ref_lap_uid = str(candidates.iloc[0]["LapUID"])
    return cargar_telemetria_vuelta(ref_lap_uid, paths)
```

- [ ] **Step 2: Add `calcular_kpis_globales`**

Append the following function to `src/dashboard/data.py`:

```python
def calcular_kpis_globales(
    scores: pd.DataFrame,
    thresholds: dict[str, Any],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Devuelve KPIs globales para mostrar en el sidebar."""
    if scores.empty:
        return {
            "total_anomalies": 0,
            "anomaly_rate": 0.0,
            "model_name": metadata.get("best_model_name", "unknown"),
            "threshold": thresholds.get("threshold", 0.0),
        }

    anomaly_count = int(scores.get("is_anomaly", pd.Series(dtype=bool)).fillna(False).sum())
    total = len(scores)
    rate = anomaly_count / total if total else 0.0
    return {
        "total_anomalies": anomaly_count,
        "anomaly_rate": rate,
        "model_name": metadata.get("best_model_name") or thresholds.get("model_name", "unknown"),
        "threshold": thresholds.get("threshold", 0.0),
    }
```

- [ ] **Step 3: Add `obtener_top_anomalous_laps`**

Append the following function to `src/dashboard/data.py`:

```python
def obtener_top_anomalous_laps(
    anomaly_by_lap: pd.DataFrame,
    year: Any | None = None,
    gp: str | None = None,
    driver: str | None = None,
    n: int = 10,
) -> pd.DataFrame:
    """Devuelve las N vueltas mas anomalas del filtro actual."""
    if anomaly_by_lap.empty:
        return pd.DataFrame(columns=["LapUID", "LapNumber", "max_anomaly_score", "max_severity"])

    filtered = anomaly_by_lap.copy()
    if year is not None:
        filtered = filtered.loc[filtered["Year"] == year]
    if gp is not None:
        filtered = filtered.loc[filtered["GP"] == gp]
    if driver is not None:
        filtered = filtered.loc[filtered["Driver"] == driver]

    severity_rank = {"normal": 0, "warning": 1, "high": 2}
    filtered = filtered.assign(
        _severity_rank=filtered["max_severity"].map(severity_rank).fillna(0)
    ).sort_values(
        ["_severity_rank", "max_anomaly_score"], ascending=[False, False]
    )

    cols = [c for c in ["LapUID", "LapNumber", "max_anomaly_score", "max_severity"] if c in filtered.columns]
    return filtered[cols].head(n).reset_index(drop=True)
```

- [ ] **Step 4: Verify syntax**

Run: `uv run python -c "from src.dashboard import data; print('ok')"`
Expected: prints `ok` with no traceback

---

### Task 3: Rewrite circuit map in `src/dashboard/charts.py`

**Files:**
- Modify: `src/dashboard/charts.py`

- [ ] **Step 1: Add color interpolation helpers**

Insert these helper functions at the top of `src/dashboard/charts.py`, just after the imports and before `_aplicar_layout_base`:

```python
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
    rgb = tuple(int(rgb_bajo[i] + (rgb_alto[i] - rgb_bajo[i]) * ratio) for i in range(3))
    return _rgb_to_hex(*rgb)


def _color_por_error(
    error_abs: float, min_err: float, max_err: float
) -> str:
    """Mapea error absoluto a un color entre ok (verde) y danger (rojo)."""
    return _interpolar_color(error_abs, min_err, max_err, TOKENS["ok"], TOKENS["danger"])
```

- [ ] **Step 2: Replace `crear_mapa_circuito` body**

Replace the entire `crear_mapa_circuito` function with:

```python
def crear_mapa_circuito(
    telemetry: pd.DataFrame, selected_sample: int | None = None
) -> go.Figure:
    fig = go.Figure()
    if telemetry.empty or not {"X", "Y"} <= set(telemetry.columns):
        return _aplicar_layout_base(fig, height=620)

    plot_data = telemetry.dropna(subset=["X", "Y"]).copy()
    if plot_data.empty:
        return _aplicar_layout_base(fig, height=620)

    # Segmentos coloreados por prediction_error
    errors = plot_data["prediction_error"].abs()
    min_err = errors.min()
    max_err = errors.max()

    n = len(plot_data)
    segment_size = 3
    for i in range(0, n - 1, segment_size):
        end = min(i + segment_size + 1, n)
        subset = plot_data.iloc[i:end]
        mid_error = subset["prediction_error"].abs().mean()
        color = _color_por_error(mid_error, min_err, max_err)
        fig.add_trace(
            go.Scatter(
                x=subset["X"],
                y=subset["Y"],
                mode="lines",
                line={"color": color, "width": 8},
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # Markers por severidad (warning / high)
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
                    "size": 10 if severity == "warning" else 13,
                    "color": SEVERITY_COLORS[severity],
                    "line": {"color": TOKENS["bg"], "width": 2},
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

    # Punto seleccionado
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
                        "size": 18,
                        "color": TOKENS["danger"],
                        "line": {"color": TOKENS["text"], "width": 2},
                        "opacity": 0.9,
                    },
                    name="Selected",
                    hoverinfo="skip",
                )
            )

    fig.update_xaxes(visible=False, scaleanchor="y", scaleratio=1)
    fig.update_yaxes(visible=False)
    fig.update_layout(
        dragmode=False,
        xaxis_fixedrange=True,
        yaxis_fixedrange=True,
    )
    return _aplicar_layout_base(fig, height=620)
```

- [ ] **Step 3: Verify syntax**

Run: `uv run python -c "from src.dashboard import charts; print('ok')"`
Expected: prints `ok`

---

### Task 4: Rewrite telemetry chart in `src/dashboard/charts.py`

**Files:**
- Modify: `src/dashboard/charts.py`

- [ ] **Step 1: Add helper for anomaly intervals**

Insert the following helper function in `src/dashboard/charts.py`, after the color helpers and before `_aplicar_layout_base`:

```python
def _obtener_intervalos_anomalias(df: pd.DataFrame, x_col: str) -> list[tuple[float, float]]:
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
```

- [ ] **Step 2: Replace `crear_grafico_telemetria`**

Replace the entire `crear_grafico_telemetria` function with:

```python
def crear_grafico_telemetria(
    telemetry: pd.DataFrame,
    selected_sample: int | None = None,
    thresholds: dict | None = None,
    telemetry_referencia: pd.DataFrame | None = None,
) -> go.Figure:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=("Speed & RPM", "Throttle & Brake", "Prediction error"),
        specs=[[{"secondary_y": True}], [{}], [{}]],
        row_heights=[0.38, 0.28, 0.34],
    )
    if telemetry.empty:
        return _aplicar_layout_base(fig, height=480)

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
                line={"color": TOKENS["text_muted"], "width": 1.2},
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
                line={"color": TOKENS["text"], "width": 1.5},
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
                line={"color": TOKENS["warning"], "width": 1.5},
                name="Brake",
            ),
            row=2,
            col=1,
        )

    # Panel 3: prediction_error + y_true + y_hat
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
    if "y_true" in telemetry.columns:
        fig.add_trace(
            go.Scattergl(
                x=telemetry[x_column],
                y=telemetry["y_true"],
                mode="lines",
                line={"color": TOKENS["text_muted"], "width": 1.0, "dash": "dot"},
                name="Actual",
            ),
            row=3,
            col=1,
        )
    if "y_hat" in telemetry.columns:
        fig.add_trace(
            go.Scattergl(
                x=telemetry[x_column],
                y=telemetry["y_hat"],
                mode="lines",
                line={"color": TOKENS["ok"], "width": 1.0, "dash": "dot"},
                name="Predicted",
            ),
            row=3,
            col=1,
        )

    # Threshold band in panel 3
    threshold = (thresholds or {}).get("threshold")
    if threshold is not None:
        t = float(threshold)
        fig.add_hline(y=t, row=3, col=1, line_dash="dot", line_color=TOKENS["warning"])
        fig.add_hline(y=-t, row=3, col=1, line_dash="dot", line_color=TOKENS["warning"])
        fig.add_hrect(
            y0=-t, y1=t, row=3, col=1,
            fillcolor=TOKENS["surface_3"], opacity=0.35, line_width=0,
        )
    fig.add_hline(y=0, row=3, col=1, line_color=TOKENS["text_dim"], opacity=0.45)

    # Anomaly shading across all 3 panels
    intervals = _obtener_intervalos_anomalias(telemetry, x_column)
    for x0, x1 in intervals:
        for r in [1, 2, 3]:
            fig.add_vrect(
                x0=x0, x1=x1, row=r, col=1,
                fillcolor=TOKENS["danger"], opacity=0.08, line_width=0,
            )

    # Reference lap overlay (dotted faint lines)
    if telemetry_referencia is not None and not telemetry_referencia.empty:
        ref_x = telemetry_referencia[x_column] if x_column in telemetry_referencia.columns else telemetry_referencia.get("SampleInLap")
        for col_name, row_num in [("Speed", 1), ("RPM", 1), ("Throttle", 2), ("Brake", 2)]:
            if col_name in telemetry_referencia.columns and ref_x is not None:
                fig.add_trace(
                    go.Scattergl(
                        x=ref_x,
                        y=telemetry_referencia[col_name],
                        mode="lines",
                        line={"color": TOKENS["text_dim"], "width": 1.0, "dash": "dot"},
                        name=f"Ref {col_name}",
                        opacity=0.3,
                        showlegend=False,
                    ),
                    row=row_num,
                    col=1,
                )

    # Selected sample cursor
    if selected_sample is not None and "SampleInLap" in telemetry.columns:
        selected = telemetry.loc[telemetry["SampleInLap"].astype(int) == int(selected_sample)]
        if not selected.empty:
            selected_x = selected.iloc[0][x_column]
            for r in [1, 2, 3]:
                fig.add_vline(
                    x=selected_x, row=r, col=1,
                    line_color=TOKENS["text_dim"], line_dash="dot",
                )

    # Axis styling
    fig.update_xaxes(
        title_text=f"Distance (m)" if x_column == "Distance" else "Sample in lap",
        gridcolor=TOKENS["surface_3"], zeroline=False,
    )
    fig.update_yaxes(gridcolor=TOKENS["surface_3"], zeroline=False)
    return _aplicar_layout_base(fig, height=480)
```

- [ ] **Step 3: Verify syntax**

Run: `uv run python -c "from src.dashboard import charts; print('ok')"`
Expected: prints `ok`

---

### Task 5: Add sector bar figure to `src/dashboard/charts.py`

**Files:**
- Modify: `src/dashboard/charts.py`

- [ ] **Step 1: Append `crear_barra_sectores`**

Append the following function at the end of `src/dashboard/charts.py`:

```python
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
            x=mid, y=0,
            text=label,
            showarrow=False,
            font={"color": TOKENS["text_dim"], "size": 10, "family": "Inter, system-ui, sans-serif"},
        )

    # Indicador de posicion seleccionada
    if selected_sample is not None and "SampleInLap" in telemetry.columns:
        selected = telemetry.loc[telemetry["SampleInLap"].astype(int) == int(selected_sample)]
        if not selected.empty:
            sel_dist = selected.iloc[0]["Distance"]
            fig.add_vline(
                x=sel_dist, line_color=TOKENS["danger"], line_width=2,
            )

    fig.update_xaxes(
        range=[d_min, d_max], visible=False,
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
```

- [ ] **Step 2: Verify syntax**

Run: `uv run python -c "from src.dashboard import charts; print('ok')"`
Expected: prints `ok`

---

### Task 6: Restructure sidebar in `src/dashboard/selectors.py`

**Files:**
- Modify: `src/dashboard/selectors.py`

- [ ] **Step 1: Replace `seleccionar_contexto` body**

Replace the entire `seleccionar_contexto` function with:

```python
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
        st.sidebar.markdown('<div class="top-laps-header">Top anomalous laps</div>', unsafe_allow_html=True)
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
                top_sample = lap_scores.sort_values("anomaly_score", ascending=False).iloc[0]["SampleInLap"]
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
```

- [ ] **Step 2: Verify syntax**

Run: `uv run python -c "import ast; ast.parse(open('src/dashboard/selectors.py').read()); print('ok')"`
Expected: prints `ok`

---

### Task 7: Update `src/dashboard/components.py`

**Files:**
- Modify: `src/dashboard/components.py`

- [ ] **Step 1: Adjust `panel_circuito` for larger height and add sector bar**

Replace the `panel_circuito` function with:

```python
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
```

- [ ] **Step 2: Adjust `panel_telemetria` for 3 panels and reference lap**

Replace the `panel_telemetria` function with:

```python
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
```

- [ ] **Step 3: Verify syntax**

Run: `uv run python -c "import ast; ast.parse(open('src/dashboard/components.py').read()); print('ok')"`
Expected: prints `ok`

---

### Task 8: Integrate into `app.py`

**Files:**
- Modify: `app.py`

- [ ] **Step 1: Replace `main()` body**

Replace the `main()` function with:

```python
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
    telemetry_ref = data.cargar_telemetria_vuelta_referencia(str(lap_uid), anomaly_by_lap)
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
```

- [ ] **Step 2: Verify syntax**

Run: `uv run python -c "import ast; ast.parse(open('app.py').read()); print('ok')"`
Expected: prints `ok`

---

### Task 9: Update tests

**Files:**
- Modify: `tests/test_dashboard_charts.py`
- Modify: `tests/test_dashboard_data.py`

- [ ] **Step 1: Update `test_dashboard_charts.py`**

Replace the file content with:

```python
"""Tests para las figuras Plotly del dashboard."""

import unittest

import pandas as pd
import plotly.graph_objects as go


class TestDashboardCharts(unittest.TestCase):
    def test_circuit_chart_devuelve_figure(self):
        from src.dashboard import charts

        telemetry = pd.DataFrame(
            {
                "X": [0.0, 1.0, 2.0, 3.0, 4.0],
                "Y": [0.0, 0.5, 0.0, 0.5, 0.0],
                "Distance": [0.0, 10.0, 20.0, 30.0, 40.0],
                "SampleInLap": [1, 2, 3, 4, 5],
                "prediction_error": [0.0, 1.0, 5.0, 2.0, 0.5],
                "anomaly_score": [0.0, 1.0, 5.0, 2.0, 0.5],
                "severity": ["normal", "warning", "high", "warning", "normal"],
            }
        )

        figure = charts.crear_mapa_circuito(telemetry, selected_sample=3)

        self.assertIsInstance(figure, go.Figure)
        self.assertGreaterEqual(len(figure.data), 3)
        self.assertEqual(figure.layout.height, 620)

    def test_telemetry_chart_devuelve_figure(self):
        from src.dashboard import charts

        telemetry = pd.DataFrame(
            {
                "Distance": [0.0, 10.0, 20.0, 30.0, 40.0],
                "SampleInLap": [1, 2, 3, 4, 5],
                "Speed": [210.0, 212.0, 214.0, 215.0, 216.0],
                "Throttle": [80.0, 90.0, 100.0, 95.0, 85.0],
                "Brake": [0.0, 0.0, 1.0, 0.0, 0.0],
                "RPM": [10500.0, 10600.0, 10700.0, 10800.0, 10900.0],
                "prediction_error": [0.0, 1.0, -3.0, 2.0, 0.5],
                "y_true": [10.0, 11.0, 12.0, 13.0, 14.0],
                "y_hat": [10.0, 10.0, 15.0, 11.0, 13.5],
                "is_anomaly": [False, False, True, True, False],
                "severity": ["normal", "normal", "high", "warning", "normal"],
            }
        )

        figure = charts.crear_grafico_telemetria(
            telemetry,
            selected_sample=2,
            thresholds={"threshold": 2.5},
        )

        self.assertIsInstance(figure, go.Figure)
        self.assertEqual(len(figure._subplot_layout_grid.rows), 3)
        self.assertEqual(figure.layout.height, 480)

    def test_telemetry_chart_con_referencia(self):
        from src.dashboard import charts

        telemetry = pd.DataFrame(
            {
                "Distance": [0.0, 10.0, 20.0],
                "SampleInLap": [1, 2, 3],
                "Speed": [210.0, 212.0, 214.0],
                "Throttle": [80.0, 90.0, 100.0],
                "Brake": [0.0, 0.0, 1.0],
                "RPM": [10500.0, 10600.0, 10700.0],
                "prediction_error": [0.0, 1.0, -3.0],
                "y_true": [10.0, 11.0, 12.0],
                "y_hat": [10.0, 10.0, 15.0],
                "is_anomaly": [False, False, True],
            }
        )
        ref = pd.DataFrame(
            {
                "Distance": [0.0, 10.0, 20.0],
                "SampleInLap": [1, 2, 3],
                "Speed": [200.0, 205.0, 210.0],
                "Throttle": [70.0, 80.0, 90.0],
                "Brake": [0.0, 0.0, 0.0],
                "RPM": [10000.0, 10200.0, 10400.0],
            }
        )

        figure = charts.crear_grafico_telemetria(
            telemetry, selected_sample=2, thresholds={"threshold": 2.5}, telemetry_referencia=ref
        )
        self.assertIsInstance(figure, go.Figure)

    def test_shap_chart_devuelve_figure(self):
        from src.dashboard import charts

        shap_values = pd.DataFrame(
            {
                "feature": ["Speed", "Throttle"],
                "raw_feature_value": [210.0, 85.0],
                "shap_value": [1.5, -0.4],
                "abs_shap_value": [1.5, 0.4],
                "rank": [1, 2],
            }
        )

        figure = charts.crear_grafico_shap_local(shap_values)

        self.assertIsInstance(figure, go.Figure)
        self.assertEqual(len(figure.data), 1)

    def test_sector_bar_devuelve_figure(self):
        from src.dashboard import charts

        telemetry = pd.DataFrame(
            {
                "Distance": [0.0, 500.0, 1000.0, 1500.0, 2000.0],
                "SampleInLap": [1, 2, 3, 4, 5],
            }
        )
        figure = charts.crear_barra_sectores(telemetry, selected_sample=3)
        self.assertIsInstance(figure, go.Figure)
        self.assertEqual(figure.layout.height, 30)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Update `test_dashboard_data.py`**

Replace the file content with:

```python
"""Tests para los loaders y transformaciones del dashboard."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd


class TestDashboardData(unittest.TestCase):
    def test_loaders_devuelven_valores_vacios_si_no_existen_artefactos(self):
        from src.dashboard import data

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = data.DashboardPaths(root=Path(tmpdir))

            anomaly_scores = data.cargar_anomaly_scores(paths)
            anomaly_by_lap = data.cargar_anomaly_by_lap(paths)
            thresholds = data.cargar_thresholds(paths)
            metrics = data.cargar_model_metrics(paths)
            metadata = data.cargar_model_metadata(paths)
            shap_summary = data.cargar_shap_summary(paths)

        self.assertTrue(anomaly_scores.empty)
        self.assertIn("LapUID", anomaly_scores.columns)
        self.assertTrue(anomaly_by_lap.empty)
        self.assertIn("max_anomaly_score", anomaly_by_lap.columns)
        self.assertEqual(thresholds, {})
        self.assertTrue(metrics.empty)
        self.assertEqual(metadata, {})
        self.assertEqual(shap_summary, {})

    def test_unir_telemetria_con_scores_no_duplica_filas(self):
        from src.dashboard import data

        telemetria = pd.DataFrame(
            {
                "LapUID": ["lap-1", "lap-1", "lap-1"],
                "SampleInLap": [1, 2, 3],
                "Speed": [210.0, 212.0, 214.0],
            }
        )
        scores = pd.DataFrame(
            {
                "LapUID": ["lap-1", "lap-1"],
                "SampleInLap": [1, 3],
                "prediction_error": [0.5, -1.2],
                "anomaly_score": [0.5, 1.2],
                "severity": ["normal", "warning"],
            }
        )

        result = data.unir_telemetria_con_scores(telemetria, scores)

        self.assertEqual(len(result), 3)
        self.assertEqual(result.loc[0, "prediction_error"], 0.5)
        self.assertTrue(pd.isna(result.loc[1, "prediction_error"]))
        self.assertEqual(result.loc[2, "severity"], "warning")

    def test_normalizar_scores_antiguos_deriva_columnas_minimas(self):
        from src.dashboard import data

        scores = pd.DataFrame(
            {
                "LapUID": ["lap-1", "lap-1"],
                "SampleInLap": [1, 2],
                "y_true": [10.0, 11.0],
                "y_hat": [12.0, 8.0],
                "residual": [2.0, 3.0],
                "anomaly_score": [2.0, 3.0],
                "is_anomaly": [False, True],
            }
        )

        result = data.normalizar_anomaly_scores(scores, {"threshold": 2.5})

        self.assertEqual(result.loc[0, "prediction_error"], 2.0)
        self.assertEqual(result.loc[1, "prediction_error"], -3.0)
        self.assertEqual(result.loc[0, "absolute_error"], 2.0)
        self.assertEqual(result.loc[1, "severity"], "high")

    def test_calcular_kpis_globales_con_scores_vacios(self):
        from src.dashboard import data

        kpis = data.calcular_kpis_globales(pd.DataFrame(), {}, {"best_model_name": "RF"})
        self.assertEqual(kpis["total_anomalies"], 0)
        self.assertEqual(kpis["anomaly_rate"], 0.0)
        self.assertEqual(kpis["model_name"], "RF")

    def test_calcular_kpis_globales_con_scores(self):
        from src.dashboard import data

        scores = pd.DataFrame(
            {
                "is_anomaly": [False, True, True, False],
            }
        )
        kpis = data.calcular_kpis_globales(scores, {"threshold": 2.5}, {})
        self.assertEqual(kpis["total_anomalies"], 2)
        self.assertAlmostEqual(kpis["anomaly_rate"], 0.5)

    def test_obtener_top_anomalous_laps_filtra_y_ordena(self):
        from src.dashboard import data

        anomaly_by_lap = pd.DataFrame(
            {
                "LapUID": ["lap-a", "lap-b", "lap-c"],
                "Year": [2023, 2023, 2024],
                "GP": ["Monaco", "Monaco", "Monaco"],
                "Driver": ["VER", "VER", "VER"],
                "LapNumber": [1, 2, 3],
                "max_anomaly_score": [1.5, 5.2, 3.0],
                "max_severity": ["normal", "high", "warning"],
                "mean_anomaly_score": [0.5, 2.0, 1.0],
            }
        )
        result = data.obtener_top_anomalous_laps(anomaly_by_lap, year=2023, gp="Monaco", driver="VER", n=2)
        self.assertEqual(len(result), 2)
        self.assertEqual(result.iloc[0]["LapUID"], "lap-b")
        self.assertEqual(result.iloc[1]["LapUID"], "lap-a")

    def test_cargar_telemetria_vuelta_referencia_devuelve_vacio_si_no_hay_candidatos(self):
        from src.dashboard import data

        anomaly_by_lap = pd.DataFrame(
            {
                "LapUID": ["lap-1"],
                "Year": [2023],
                "GP": ["Monaco"],
                "Driver": ["VER"],
                "max_severity": ["high"],
                "mean_anomaly_score": [2.0],
            }
        )
        ref = data.cargar_telemetria_vuelta_referencia("lap-1", anomaly_by_lap)
        self.assertTrue(ref.empty)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 3: Run test suite**

Run: `uv run python -m unittest`
Expected: All tests pass

---

### Task 10: Manual verification

- [ ] **Step 1: Start dashboard**

Run: `uv run streamlit run app.py`

- [ ] **Step 2: Visual checklist**

Confirm:
- Sidebar is wider (~260px) and shows 4 KPIs at top
- Filters are in 2x2 grid (Year/GP, Driver/Lap)
- Top anomalous laps list appears and is clickable
- Circuit map is ~620px tall, static (no zoom/pan), thick track line
- Circuit segments are colored by prediction_error (green→yellow→red gradient)
- Sector bar S1/S2/S3 appears below circuit with red indicator line
- Telemetry panel has 3 subplots (Speed&RPM, Throttle&Brake, Prediction error)
- Telemetry x-axis shows Distance in meters
- Anomaly zones are shaded faint red across all 3 telemetry panels
- Reference lap dotted lines appear faintly when a normal lap exists for same driver/GP
- Selected sample vertical dotted line appears in all telemetry panels
- Prediction error panel shows actual vs predicted dotted lines
- Threshold band is shaded between ±threshold
- No horizontal scroll on desktop
- No tracebacks when artifacts are missing

---

## Self-Review

**1. Spec coverage:**
- Circuit static + thick + segment-colored by error → Task 3
- Sector bar S1/S2/S3 → Task 3 + Task 5
- Telemetry 3 panels, Distance axis, anomaly shading → Task 4
- Reference lap overlay → Task 4 + Task 8
- Sidebar width, KPIs, compact filters, top laps list → Task 1 + Task 6
- Layout proportions → Task 8
- README updates → Not in this plan (follow existing spec section)
- Captures convention → Not in this plan (follow existing spec section)

**2. Placeholder scan:** None found. All steps include exact code.

**3. Type consistency:**
- `telemetry_referencia: pd.DataFrame | None` used consistently in charts.py and components.py
- `kpis: dict | None` used consistently in selectors.py and app.py
- Function names match across all files

**4. No TDD:** Confirmed. Tests are updated in Task 9 after implementation.

---

## Execution Handoff

**Plan complete and saved to `docs/superpowers/plans/2026-05-02-dashboard-polish-v2.md`. Two execution options:**

**1. Subagent-Driven (recommended)** - I dispatch a fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** - Execute tasks in this session using executing-plans, batch execution with checkpoints

**Which approach?**
