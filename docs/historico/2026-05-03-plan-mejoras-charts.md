# F1 Charts & Circuit Map Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rediseñar la gráfica de telemetría separando las variables en paneles individuales como en la exportación (matplotlib) y aumentar el tamaño/claridad. Mejorar el mapa del circuito conectando los puntos mediante líneas continuas segmentadas y añadiendo la línea de meta.

**Architecture:** Modificación de `crear_grafico_telemetria` para usar 5 subplots independientes (`Speed`, `Throttle`, `Brake`, `RPM`, `prediction_error / anomaly_score`) con colores estilo Matplotlib (`#c0392b` y `#34495e`). Modificación de `crear_mapa_circuito` para usar un enfoque de segmentos contiguos colorizados por el error, en lugar de un trazado gris con scatter plots superpuestos dispersos.

**Tech Stack:** Python, Plotly, Pandas.

---

### Task 1: Refactorizar Subplots de Telemetría (Layout y Espaciado)

**Files:**
- Modify: `src/dashboard/charts.py`
- Modify: `tests/test_dashboard_charts.py`

- [ ] **Step 1: Modificar el test para reflejar 5 paneles separados**

```python
# En tests/test_dashboard_charts.py (test_telemetry_chart_devuelve_figure)
    # Cambiar aserciones sobre paneles:
    # 5 paneles fijos + quiza y_true (que es panel 6)
    self.assertEqual(figure.layout.height, 1000) # Incrementado de 640 a 1000
    
# En tests/test_dashboard_charts.py (test_telemetria_tiene_4_subplots)
    # Renombrar a test_telemetria_tiene_multiples_subplots
    self.assertGreaterEqual(len(yaxes), 5)
    self.assertEqual(fig.layout.height, 1000)
```

- [ ] **Step 2: Ejecutar test para verificar fallo**

Run: `uv run python -m unittest tests/test_dashboard_charts.py`
Expected: FALLA por aserción de altura (640 != 1000) y número de ejes Y.

- [ ] **Step 3: Modificar función `crear_grafico_telemetria` (estructura `make_subplots`)**

```python
# En src/dashboard/charts.py (dentro de crear_grafico_telemetria)
    fig = make_subplots(
        rows=6, # 5 principales + 1 opcional para y_true vs y_hat
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        subplot_titles=(
            "Speed (km/h)",
            "Throttle (%)",
            "Brake (%)",
            "RPM",
            "Prediction error",
            "Predicción vs realidad (y_true / y_hat)"
        ),
        row_heights=[0.18, 0.14, 0.14, 0.14, 0.20, 0.20],
    )
    if telemetry.empty:
        return _aplicar_layout_base(fig, height=1000)

    # Actualizar height final a 1000
```

- [ ] **Step 4: Commit**

```bash
git add src/dashboard/charts.py tests/test_dashboard_charts.py
git commit -m "refactor(dashboard): reestructurar layout de telemetria a 6 filas"
```

### Task 2: Colorear y poblar las trazas al estilo matplotlib

**Files:**
- Modify: `src/dashboard/charts.py`

- [ ] **Step 1: Implementar trazados individuales**

```python
# En src/dashboard/charts.py (crear_grafico_telemetria)
    # Reemplazar la insercion actual de Speed, RPM, Throttle, Brake
    COLOR_TARGET = "#c0392b"
    COLOR_REF = "#34495e"
    
    # 1. Speed
    if "Speed" in telemetry.columns:
        fig.add_trace(go.Scattergl(x=telemetry[x_column], y=telemetry["Speed"], mode="lines",
                      line={"color": COLOR_TARGET, "width": 2.0}, name="Speed"), row=1, col=1)
                      
    # 2. Throttle
    if "Throttle" in telemetry.columns:
        fig.add_trace(go.Scattergl(x=telemetry[x_column], y=telemetry["Throttle"], mode="lines",
                      line={"color": COLOR_TARGET, "width": 2.0}, name="Throttle"), row=2, col=1)

    # 3. Brake
    if "Brake" in telemetry.columns:
        fig.add_trace(go.Scattergl(x=telemetry[x_column], y=telemetry["Brake"], mode="lines",
                      line={"color": COLOR_TARGET, "width": 2.0}, name="Brake"), row=3, col=1)

    # 4. RPM
    if "RPM" in telemetry.columns:
        fig.add_trace(go.Scattergl(x=telemetry[x_column], y=telemetry["RPM"], mode="lines",
                      line={"color": COLOR_TARGET, "width": 2.0}, name="RPM"), row=4, col=1)

    # 5. Error
    if "prediction_error" in telemetry.columns:
        fig.add_trace(go.Scattergl(x=telemetry[x_column], y=telemetry["prediction_error"], mode="lines",
                      line={"color": COLOR_TARGET, "width": 2.0}, name="Prediction error"), row=5, col=1)
                      
    # Ref overlays
    if telemetry_referencia is not None and not telemetry_referencia.empty:
        ref_x = telemetry_referencia[x_column] if x_column in telemetry_referencia.columns else telemetry_referencia.get("SampleInLap")
        for col_name, row_num in [("Speed", 1), ("Throttle", 2), ("Brake", 3), ("RPM", 4)]:
            if col_name in telemetry_referencia.columns and ref_x is not None:
                fig.add_trace(go.Scattergl(x=ref_x, y=telemetry_referencia[col_name], mode="lines",
                              line={"color": COLOR_REF, "width": 1.5}, name=f"Ref {col_name}", opacity=0.9, showlegend=False),
                              row=row_num, col=1)
                              
    # Mantener el shading de anomalias iterando sobre filas 1 a 5
    # Mantener y_true y_hat en row 6
```

- [ ] **Step 2: Verificar tests**

Run: `uv run python -m unittest tests/test_dashboard_charts.py`
Expected: PASAN.

- [ ] **Step 3: Commit**

```bash
git add src/dashboard/charts.py
git commit -m "feat(dashboard): estilo matplotlib en graficas de telemetria plotly"
```

### Task 3: Mapa de circuito contiguo y coloreado

**Files:**
- Modify: `src/dashboard/charts.py`
- Modify: `tests/test_dashboard_charts.py`

- [ ] **Step 1: Escribir tests / Modificar aserciones**

```python
# test_mapa_circuito_usa_pocos_traces
# En vez de markers, ahora generaremos una linea base gruesa y el coloreo
# No necesitamos cambiar la asercion si seguimos debajo de 5 trazas
```

- [ ] **Step 2: Refactorizar `crear_mapa_circuito` (Reemplazar scatter por trayectorias o un scatter continuo denso)**

Para tener una línea de circuito coloreada continuamente según la intensidad del error:
Dado que en Plotly un `Scatter` line no puede tener multi-color continuo en su trazado (requeriría múltiples segmentos que es costoso), la forma F1 clásica de hacerlo en Plotly es un `Scatter` denso con markers contiguos que dan la ilusión de una línea, o dibujar la línea base y sobre ella un `Scatter` con markers que varían de color según el error pero con mayor densidad/tamaño que los actuales.

```python
# En src/dashboard/charts.py (crear_mapa_circuito)
    # Trazado base (Gris oscuro)
    fig.add_trace(
        go.Scatter(
            x=plot_data["X"], y=plot_data["Y"],
            mode="lines",
            line={"color": TOKENS["surface_3"], "width": 12}, # Mas ancho
            hoverinfo="skip", showlegend=False
        )
    )

    # Linea contigua de error
    if "prediction_error" in plot_data.columns:
        errors = plot_data["prediction_error"].abs()
        fig.add_trace(
            go.Scatter(
                x=plot_data["X"], y=plot_data["Y"],
                mode="markers",
                marker={
                    "size": 8, # Mayor tamaño para que se solapen y parezcan linea
                    "color": errors,
                    "colorscale": "YlOrRd", # Scala clara (Amarillo -> Rojo -> Fuerte)
                    "showscale": True,
                    "colorbar": {"title": {"text": "│error│", "font": {"color": TOKENS["text_muted"]}}, "thickness": 10},
                },
                hovertemplate="Error %{marker.color:.3f}<extra></extra>",
                showlegend=False,
            )
        )
        
    # Añadir un marcador START/FINISH (Muestra 0 o minima)
    min_idx = plot_data.index.min()
    start_row = plot_data.loc[min_idx]
    fig.add_trace(
        go.Scatter(
            x=[start_row["X"]], y=[start_row["Y"]],
            mode="markers+text",
            marker={"symbol": "diamond", "size": 16, "color": "white", "line": {"color": "black", "width": 2}},
            text=["START / FINISH"],
            textposition="top right",
            textfont={"color": "white", "size": 14, "weight": "bold"},
            name="S/F Line", hoverinfo="skip"
        )
    )
```

- [ ] **Step 3: Verificar los tests**

Run: `uv run python -m unittest tests/test_dashboard_charts.py`

- [ ] **Step 4: Commit**

```bash
git add src/dashboard/charts.py
git commit -m "feat(dashboard): mapa circuito continuo con colores y linea de meta"
```
