# Mejoras UX/UI Dashboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reestructurar el dashboard para dar protagonismo al mapa a ancho completo, cambiar el flujo de selección a una lista priorizada de anomalías, aumentar legibilidad (+25% tamaño de fuente) y simplificar paneles de métricas.

**Architecture:** Modificación del layout en `app.py` pasando de columnas a stacks horizontales completos. Reemplazo del selector jerárquico de `selectors.py` por una tabla interactiva (`st.dataframe` con `on_select`). Rediseño del indicador Plotly a `bullet` horizontal.

**Tech Stack:** Python, Streamlit, Plotly.

---

### Task 1: Ocultar RMSE de la cabecera

**Files:**
- Modify: `/home/sergio/TFG/f1-timeseries-tfg/src/dashboard/components.py`

- [ ] **Step 1: Write the failing test / Verify state**

Run: `grep -n "RMSE" /home/sergio/TFG/f1-timeseries-tfg/src/dashboard/components.py`
Expected: Encontrar referencias a RMSE en la función `kpis_hero`.

- [ ] **Step 2: Write minimal implementation**

Reemplazar la función `kpis_hero` en `src/dashboard/components.py` (alrededor de la línea 50):

```python
def kpis_hero(kpis: dict, metrics: pd.DataFrame, metadata: dict) -> None:
    from src.dashboard import copy as txt

    model_name = kpis.get("model_name", "unknown")

    cols = st.columns(3)
    items = [
        (f"{kpis.get('total_samples', 0):,}", txt.KPI_VUELTAS),
        (
            f"{kpis.get('anomaly_rate', 0.0):.2%}",
            tooltip_label(txt.KPI_TASA, "anomaly_score"),
        ),
        (f"{model_name}", tooltip_label(txt.KPI_MODELO, "Modelo activo")),
    ]
    for col, (value, label) in zip(cols, items):
        with col:
            st.markdown(
                f'<div class="kpi-hero">{value}</div>'
                f'<div class="kpi-hero-label">{label}</div>',
                unsafe_allow_html=True,
            )
```

- [ ] **Step 3: Commit**

```bash
git add src/dashboard/components.py
git commit -m "feat(dashboard): remover rmse del kpi hero superior"
```

### Task 2: Simplificar panel de métricas

**Files:**
- Modify: `/home/sergio/TFG/f1-timeseries-tfg/src/dashboard/components.py`

- [ ] **Step 1: Write minimal implementation**

Reemplazar la función `panel_metricas` en `src/dashboard/components.py` (alrededor de la línea 142):

```python
def panel_metricas(
    metrics: pd.DataFrame, thresholds: dict, scores: pd.DataFrame, metadata: dict
) -> None:
    st.markdown('<div class="panel-title">Model metrics</div>', unsafe_allow_html=True)
    if metrics.empty:
        empty_state("No model metrics found.", "Run the training phase first.")
        return

    st.dataframe(metrics.sort_values("RMSE"), use_container_width=True, hide_index=True)
```

- [ ] **Step 2: Commit**

```bash
git add src/dashboard/components.py
git commit -m "refactor(dashboard): mostrar solo la tabla en panel de metricas"
```

### Task 3: Aumentar fuentes un 25%

**Files:**
- Modify: `/home/sergio/TFG/f1-timeseries-tfg/src/dashboard/styles.py`

- [ ] **Step 1: Write minimal implementation**

Actualizar los tamaños de fuente en `css()` dentro de `src/dashboard/styles.py`:

```python
# Reemplazar bloques relevantes dentro de css():
# .stApp: font-size base de 16px a 20px
# .f1-title: 36px a 45px
# .f1-caption: 13px a 16px
# .panel-title: 13px a 16px
# .metric-number: 30px a 38px
# .metric-label: 12px a 15px
# .row-kv: 14px a 18px
# .badge: 12px a 15px
# .sidebar-kpi-value: 20px a 25px
# .sidebar-kpi-label: 11px a 14px
# .top-laps-header: 12px a 15px
# .kpi-hero: 48px a 60px
# .kpi-hero-label: 12px a 15px
# .section-title: 20px a 25px
# .section-caption: 13px a 16px

# Ejemplo de como debe quedar stApp y f1-title:
    .stApp {{
      background: var(--bg);
      color: var(--text);
      font-family: Inter, Geist, Manrope, system-ui, sans-serif;
      font-size: 20px; /* Añadido base */
      font-feature-settings: "tnum" 1;
      font-weight: 400;
    }}
    .f1-title {{
      color: var(--text);
      font-size: 45px;
      font-weight: 700;
      margin: 0;
      letter-spacing: -0.5px;
    }}
    .metric-number {{
      color: var(--text);
      font-size: 38px;
      font-weight: 500;
      line-height: 1.1;
    }}
    .kpi-hero {{
      color: var(--text);
      font-size: 60px;
      font-weight: 700;
      line-height: 1.0;
      font-feature-settings: "tnum" 1;
    }}
```
*(Se debe aplicar a todas las clases CSS incrementando ~25%)*

- [ ] **Step 2: Commit**

```bash
git add src/dashboard/styles.py
git commit -m "style(dashboard): incrementar tamano de fuentes un 25 por ciento"
```

### Task 4: Nuevo flujo de selección de anomalías

**Files:**
- Modify: `/home/sergio/TFG/f1-timeseries-tfg/src/dashboard/selectors.py`
- Modify: `/home/sergio/TFG/f1-timeseries-tfg/app.py`

- [ ] **Step 1: Modificar `selectors.py`**

Cambiar la lógica para mostrar desplegables globales, y delegar la tabla a la interfaz principal.

```python
def filtros_horizontales(anomaly_by_lap: pd.DataFrame) -> dict:
    if anomaly_by_lap.empty:
        return {"year": None, "gp": None, "driver": None}

    c1, c2, c3 = st.columns(3)

    years = ["Todos"] + sorted(anomaly_by_lap["Year"].dropna().unique().tolist())
    year = _selectbox(c1, "Año", years, "year")
    
    filtered = anomaly_by_lap.copy()
    if year and year != "Todos":
        filtered = filtered.loc[filtered["Year"] == year]

    gps = ["Todos"] + sorted(filtered["GP"].dropna().unique().tolist())
    gp = _selectbox(c2, "GP", gps, "gp")
    if gp and gp != "Todos":
        filtered = filtered.loc[filtered["GP"] == gp]

    drivers = ["Todos"] + sorted(filtered["Driver"].dropna().unique().tolist())
    driver = _selectbox(c3, "Piloto", drivers, "driver")

    return {"year": year if year != "Todos" else None, 
            "gp": gp if gp != "Todos" else None, 
            "driver": driver if driver != "Todos" else None}
```

- [ ] **Step 2: Actualizar `app.py` para usar la tabla principal de selección**

Reestructurar la ZONA A en `app.py` para poner la tabla de anomalías (filtrada) arriba del mapa.

```python
    # === Filtros ===
    context = selectors.filtros_horizontales(anomaly_by_lap)
    
    # Generar tabla filtrada
    df_filtrado = anomaly_by_lap.copy()
    if context["year"]: df_filtrado = df_filtrado[df_filtrado["Year"] == context["year"]]
    if context["gp"]: df_filtrado = df_filtrado[df_filtrado["GP"] == context["gp"]]
    if context["driver"]: df_filtrado = df_filtrado[df_filtrado["Driver"] == context["driver"]]
    
    df_filtrado = df_filtrado.sort_values("max_anomaly_score", ascending=False)
    
    st.markdown("### Selecciona una anomalía")
    event = st.dataframe(
        df_filtrado[["Year", "GP", "Driver", "LapNumber", "max_anomaly_score"]].head(50),
        use_container_width=True,
        on_select="rerun",
        selection_mode="single-row"
    )
    
    lap_uid = None
    if event and event.selection and event.selection.rows:
        idx = event.selection.rows[0]
        lap_uid = str(df_filtrado.iloc[idx]["LapUID"])
    elif not df_filtrado.empty:
        lap_uid = str(df_filtrado.iloc[0]["LapUID"])
```

- [ ] **Step 3: Commit**

```bash
git add src/dashboard/selectors.py app.py
git commit -m "feat(dashboard): rediseño flujo seleccion a tabla priorizada"
```

### Task 5: Mapa a ancho completo e Indicador Horizontal

**Files:**
- Modify: `/home/sergio/TFG/f1-timeseries-tfg/app.py`
- Modify: `/home/sergio/TFG/f1-timeseries-tfg/src/dashboard/charts.py`

- [ ] **Step 1: Crear Bullet Chart en `charts.py`**

Modificar `crear_gauge_score` para usar `mode="gauge+number"`, `gauge={"shape": "bullet"}`.

```python
def crear_gauge_score(
    score: float, threshold: float, warning_threshold: float | None, severity: str
) -> go.Figure:
    max_axis = max(threshold * 1.6, score * 1.15, threshold + 0.01)
    warning = warning_threshold if warning_threshold is not None else threshold * 0.7
    color_by_severity = {"normal": TOKENS["ok"], "warning": TOKENS["warning"], "high": TOKENS["danger"]}
    
    fig = go.Figure(go.Indicator(
        mode="number+gauge", value=float(score),
        domain={'x': [0.1, 1], 'y': [0.2, 0.9]},
        title={'text': "Score", 'font': {"color": TOKENS["text_muted"], "size": 18}},
        number={'font': {"color": TOKENS["text"], "size": 28}, 'valueformat': ".3f"},
        gauge={
            'shape': "bullet",
            'axis': {'range': [None, max_axis]},
            'threshold': {
                'line': {'color': TOKENS["text"], 'width': 3},
                'thickness': 0.75,
                'value': threshold},
            'steps': [
                {'range': [0, warning], 'color': "rgba(168, 216, 196, 0.18)"},
                {'range': [warning, threshold], 'color': "rgba(217, 164, 65, 0.20)"},
                {'range': [threshold, max_axis], 'color': "rgba(179, 38, 30, 0.22)"}],
            'bar': {'color': color_by_severity.get(severity, TOKENS["text"])}
        }
    ))
    return _aplicar_layout_base(fig, height=120)
```

- [ ] **Step 2: Eliminar columnas en `app.py`**

Asegurar que `col_circuit, col_score = st.columns([1.7, 1])` sea reemplazado por ejecución lineal.

```python
    # En app.py, eliminar las columnas:
    components.panel_circuito(telemetry, sample_in_lap)
    components.panel_score(lap_scores, sample_in_lap, thresholds) # Ahora se renderizará debajo
```

- [ ] **Step 3: Commit**

```bash
git add src/dashboard/charts.py app.py
git commit -m "feat(dashboard): mapa a ancho completo e indicador score horizontal"
```

### Task 6: Igualar telemetría a exportaciones

**Files:**
- Modify: `/home/sergio/TFG/f1-timeseries-tfg/src/dashboard/charts.py`

- [ ] **Step 1: Ajustar grosores en `crear_grafico_telemetria`**

```python
    # Asegurar que line_width coincida con matplotlib.
    # Por ejemplo, cambiar los widths de 1.8, 1.0, 1.4 a valores uniformes de 2.0
    # Ejemplo para Speed:
    line={"color": TOKENS["cyan_muted"], "width": 2.0}
    # Aplicar a todos los trazos (`Speed`, `RPM`, `Throttle`, `Brake`, `prediction_error`, `y_true`, `y_hat`).
```

- [ ] **Step 2: Commit**

```bash
git add src/dashboard/charts.py
git commit -m "style(dashboard): homogeneizar grosor de lineas de telemetria"
```

---

## Estrategia de Migración (Vite, React, FastAPI)

Para mover este dashboard a un stack moderno estándar de web, separaremos el backend (cálculo y datos) del frontend (visualización).

### 1. Backend (FastAPI + FastF1)
- **Servicio REST API**: Un servidor Python usando `FastAPI`.
- **Persistencia**: Mantener el almacenamiento en `.parquet`.
- **Endpoints sugeridos**:
  - `GET /api/anomalies` -> Devuelve la lista agregada global.
  - `GET /api/telemetry/{lap_uid}` -> Devuelve JSON/Apache Arrow de la vuelta.
  - `GET /api/metrics` -> Datos para la tabla de modelo.

### 2. Frontend (Vite + React + Tailwind)
- **Framework & Build Tool**: `React 18` con `Vite` para compilación rápida.
- **Estilos**: `Tailwind CSS`. Permite crear las variables equivalentes a `styles.py` de forma limpia en `tailwind.config.js`.
- **Gráficas**: Cambiar Plotly de Python a `Plotly.js` (vía `react-plotly.js`) o `Recharts` (recomendado para series temporales más ligeras).
- **Tablas**: `TanStack Table` (React Table) para la lista jerarquizada de anomalías con ordenación/filtrado embebido de alta velocidad.
- **Gestión de estado**: `Zustand` para guardar globalmente el contexto (`year`, `gp`, `lap_uid`, `sample_in_lap`) sin prop drilling.

### 3. Beneficios del cambio
- **Rendimiento**: Streamlit redibuja (hace rerun) del script entero ante cada click. En React, interactuar con el mapa o los filtros es instantáneo.
- **Responsive**: Flexibilidad absoluta para redimensionar en móviles.
- **Componentización estricta**: Los paneles visuales se desconectan completamente de los cálculos de F1.
