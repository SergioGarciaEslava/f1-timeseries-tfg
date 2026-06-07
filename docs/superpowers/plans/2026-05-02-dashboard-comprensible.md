# Plan: Dashboard comprensible (rediseño v3)

> Plan ejecutable por fases. Cada fase es un commit y produce un cambio visible al refrescar el dashboard. El usuario valida fase a fase antes de seguir.

**Goal:** Rediseñar el dashboard de Streamlit para que sea comprensible (no solo bonito): jerarquía clara, narrativa global → vuelta → muestra → explicación, copy en español con términos técnicos en inglés, tooltips explicativos, sin sidebar.

**Architecture:** Mismo módulo `src/dashboard/`. Se introduce `copy.py` para textos centralizados y glosario. `app.py` reorganiza el layout en 3 zonas verticales sin sidebar. `components.py` añade gauge de score, captions y tooltips. `charts.py` refactoriza telemetría a 4 paneles separados y arregla render del mapa.

**Tech stack:** Python 3.11, Streamlit, Plotly, pandas. Sin nuevas dependencias.

**Decisiones tomadas (brainstorming previo):**
- Idioma: español, manteniendo términos técnicos en inglés (anomaly score, threshold, SHAP, prediction error).
- Sin sidebar — filtros en fila horizontal arriba.
- Orden narrativo: (1) global, (2) muestra+circuito, (3) telemetría+SHAP.
- Color acento: rojo F1 `#E10600` para selección/CTAs.

**Validación visual al final de cada fase:**
```bash
uv run streamlit run app.py
```
Refrescar pestaña, comprobar el cambio descrito en la fase.

**Tests automatizados:** solo se actualizan cuando cambia lógica de datos (`data.py`). Las fases visuales no tocan tests.

---

## Fase 1: Tipografía, color acento y módulo `copy.py`

**Objetivo:** Sentar la base visual y centralizar todos los textos en español. Sin esta fase, las siguientes no tienen donde colgar copy ni jerarquía.

**Files:**
- Create: `src/dashboard/copy.py`
- Modify: `src/dashboard/styles.py`

- [ ] **1.1 Crear `src/dashboard/copy.py` con textos y glosario**

```python
"""Textos en español y glosario técnico del dashboard.

Centralizado para iterar sobre la copy sin tocar componentes.
"""

TITULO = "F1 Anomaly Intelligence"
SUBTITULO = "Detección de anomalías en telemetría de Fórmula 1"

KPI_VUELTAS = "Vueltas analizadas"
KPI_TASA = "Tasa de anomalías"
KPI_MODELO = "Modelo activo"
KPI_RMSE = "RMSE"

FILTRO_YEAR = "Temporada"
FILTRO_GP = "Gran Premio"
FILTRO_DRIVER = "Piloto"
FILTRO_LAP = "Vuelta"
FILTRO_ANOMALIA = "Anomalía"

ZONA_A_TITULO = "Vuelta seleccionada"
ZONA_A_CAPTION = (
    "Mapa del circuito con las muestras anómalas resaltadas. "
    "El punto rojo grande es la muestra seleccionada."
)

ZONA_B_TITULO = "Muestra anómala"
ZONA_B_CAPTION = (
    "Score de anomalía de la muestra seleccionada y su comparación con el threshold."
)

ZONA_C_TITULO_TELEMETRIA = "Telemetría sincronizada"
ZONA_C_CAPTION_TELEMETRIA = (
    "Series temporales de la vuelta. Las bandas rojas marcan zonas anómalas. "
    "La línea punteada es una vuelta de referencia limpia del mismo piloto."
)

ZONA_C_TITULO_SHAP = "Explicación local (SHAP)"
ZONA_C_CAPTION_SHAP = (
    "Cuánto empuja cada feature la predicción hacia arriba (morado) o hacia abajo (cian) "
    "en esta muestra concreta."
)

ZONA_C_TITULO_METRICAS = "Rendimiento del modelo"
ZONA_C_CAPTION_METRICAS = (
    "Métricas de error sobre el conjunto de test. RMSE penaliza más los errores grandes."
)

EMPTY_NO_SCORES = "No hay scores de anomalía cargados."
EMPTY_NO_SCORES_DETAIL = "Ejecuta la fase de entrenamiento con detección de anomalías activada."
EMPTY_NO_LAP = "Selecciona una vuelta en los filtros."
EMPTY_NO_TELEMETRY = "No hay telemetría disponible para esta vuelta."
EMPTY_NO_SHAP = "No hay valores SHAP para esta muestra."
EMPTY_NO_SHAP_DETAIL = "Solo se explican las anomalías top."

GLOSARIO = {
    "anomaly_score": (
        "Score de anomalía. Es el error absoluto de la predicción del modelo "
        "para esta muestra. Cuanto mayor, más se aleja la predicción de la realidad."
    ),
    "threshold": (
        "Umbral de decisión. Por encima de este valor, la muestra se clasifica "
        "como anómala. Calculado a partir del percentil 99 del error en train."
    ),
    "visual_warning_threshold": (
        "Umbral visual de advertencia (warning). Por debajo del threshold pero "
        "ya sospechoso. Útil para revisar manualmente."
    ),
    "prediction_error": (
        "Error de predicción con signo: y_hat menos y_true. "
        "Positivo = el modelo sobrestima la distancia del siguiente segundo."
    ),
    "y_true": "Distancia real recorrida en el siguiente segundo (target).",
    "y_hat": "Distancia predicha por el modelo para el siguiente segundo.",
    "SHAP": (
        "SHapley Additive exPlanations. Atribuye a cada feature una contribución "
        "(positiva o negativa) sobre la predicción para una muestra concreta."
    ),
    "RMSE": "Root Mean Squared Error. Penaliza más los errores grandes.",
    "MAE": "Mean Absolute Error. Promedio del error absoluto.",
    "severity": "Severidad: normal / warning / high según los thresholds.",
}
```

- [ ] **1.2 Actualizar `src/dashboard/styles.py` — añadir token de acento y reescribir CSS para jerarquía tipográfica**

Reemplazar la constante `TOKENS` y la función `css()` para que:
1. Añada `accent: "#E10600"` (rojo F1).
2. Defina clases `.kpi-hero` (48px/700), `.kpi-hero-label` (12px uppercase), `.section-title` (20px/600), `.section-caption` (13px text_muted), `.glossary-icon` (12px text_dim, hoverable).
3. Aumente el peso de `.f1-title` a 700 y tamaño a 36px.
4. Marque `.stApp` con `font-weight: 400` por defecto (números siguen `tnum`).

```python
TOKENS = {
    "bg": "#0D0C0B",
    "surface": "#151412",
    "surface_2": "#1C1A17",
    "surface_3": "#24211D",
    "border": "rgba(250, 249, 246, 0.10)",
    "border_strong": "rgba(250, 249, 246, 0.18)",
    "text": "#FAF9F6",
    "text_muted": "#AFAEAC",
    "text_dim": "#868584",
    "danger": "#B3261E",
    "warning": "#D9A441",
    "ok": "#A8D8C4",
    "explain": "#8E7AB5",
    "cyan_muted": "#7FBBC2",
    "accent": "#E10600",
}
```

CSS añadido a `css()`:

```css
.kpi-hero {
  color: var(--text);
  font-size: 48px;
  font-weight: 700;
  line-height: 1.0;
  font-feature-settings: "tnum" 1;
}
.kpi-hero-label {
  color: var(--text-muted);
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 1.2px;
  margin-top: 0.35rem;
}
.section-title {
  color: var(--text);
  font-size: 20px;
  font-weight: 600;
  margin: 0.25rem 0 0.15rem 0;
}
.section-caption {
  color: var(--text-muted);
  font-size: 13px;
  margin-bottom: 0.9rem;
}
.f1-title {
  font-weight: 700;
  font-size: 36px;
}
.accent { color: var(--accent); }
```

- [ ] **1.3 Verificar visualmente**

Ejecutar `uv run streamlit run app.py`. La cabecera debe verse en negrita más grande. Resto del dashboard sigue igual (cambios estructurales en fase 2). Sin tests que correr.

- [ ] **1.4 Commit**

```bash
git add src/dashboard/copy.py src/dashboard/styles.py
git commit -m "feat(dashboard): añadir copy.py y tipografía con jerarquía"
```

---

## Fase 2: Reestructurar `app.py` — quitar sidebar, layout en 3 zonas

**Objetivo:** El cambio estructural más grande. Sin sidebar. Filtros horizontales arriba. KPIs hero arriba. 3 zonas verticales: A (vuelta+muestra), B (telemetría), C (SHAP+métricas).

**Files:**
- Modify: `app.py`
- Modify: `src/dashboard/selectors.py` — la función `seleccionar_contexto` ya no usa sidebar
- Modify: `src/dashboard/components.py` — añadir `kpis_hero()` y `filtros_horizontales()`

- [ ] **2.1 Añadir `kpis_hero` en `components.py`**

```python
def kpis_hero(kpis: dict, metrics: pd.DataFrame, metadata: dict) -> None:
    """3 KPIs grandes arriba: vueltas, tasa, modelo+RMSE."""
    from src.dashboard import copy as txt

    model_name = kpis.get("model_name", "unknown")
    rmse = "-"
    if not metrics.empty:
        active = metrics.loc[metrics["model"] == model_name]
        if not active.empty:
            rmse = f"{float(active.iloc[0]['RMSE']):.3f}"

    cols = st.columns(3)
    items = [
        (str(kpis.get("total_samples", "-")), txt.KPI_VUELTAS),
        (f"{kpis.get('anomaly_rate', 0.0):.2%}", txt.KPI_TASA),
        (f"{model_name}  ·  RMSE {rmse}", txt.KPI_MODELO),
    ]
    for col, (value, label) in zip(cols, items):
        with col:
            st.markdown(
                f'<div class="kpi-hero">{value}</div>'
                f'<div class="kpi-hero-label">{label}</div>',
                unsafe_allow_html=True,
            )
```

- [ ] **2.2 Añadir helper `total_samples` en `data.calcular_kpis_globales`**

Modificar `src/dashboard/data.py:371-396` para añadir `"total_samples": int(len(scores))` en ambas ramas del retorno.

Test (añadir a `tests/test_dashboard_data.py`):

```python
def test_calcular_kpis_globales_incluye_total_samples(self):
    scores = pd.DataFrame({"is_anomaly": [True, False, False]})
    kpis = data.calcular_kpis_globales(scores, {}, {})
    self.assertEqual(kpis["total_samples"], 3)
```

Run: `uv run python -m unittest tests.test_dashboard_data -v`
Esperado: PASS.

- [ ] **2.3 Reescribir `selectors.seleccionar_contexto` para fila horizontal**

Reemplaza la implementación entera. Usa `st.columns(5)` y devuelve el dict igual que antes. No usa `st.sidebar`. Mueve la lista "Top anomalous laps" fuera de selectors — la renderiza `app.py` dentro de la zona A.

```python
"""Selectores horizontales (sin sidebar)."""

from __future__ import annotations
import pandas as pd
import streamlit as st

from src.dashboard import copy as txt
from src.dashboard.data import seleccionar_vuelta_por_defecto


def _selectbox(container, label: str, options: list, key: str, help_text: str | None = None):
    if not options:
        return None
    previous = st.session_state.get(key)
    index = options.index(previous) if previous in options else 0
    return container.selectbox(label, options, index=index, key=key, help=help_text)


def filtros_horizontales(anomaly_by_lap: pd.DataFrame, scores: pd.DataFrame) -> dict:
    if anomaly_by_lap.empty:
        return {"lap_uid": None, "sample_in_lap": None}

    default_lap_uid = seleccionar_vuelta_por_defecto(anomaly_by_lap)
    st.session_state.setdefault("lap_uid", default_lap_uid)

    c1, c2, c3, c4, c5 = st.columns(5)
    years = sorted(anomaly_by_lap["Year"].dropna().unique().tolist())
    year = _selectbox(c1, txt.FILTRO_YEAR, years, "year")
    filtered = anomaly_by_lap.loc[anomaly_by_lap["Year"] == year] if year else anomaly_by_lap

    gps = sorted(filtered["GP"].dropna().unique().tolist())
    gp = _selectbox(c2, txt.FILTRO_GP, gps, "gp")
    filtered = filtered.loc[filtered["GP"] == gp] if gp else filtered

    drivers = sorted(filtered["Driver"].dropna().unique().tolist())
    driver = _selectbox(c3, txt.FILTRO_DRIVER, drivers, "driver")
    filtered = filtered.loc[filtered["Driver"] == driver] if driver else filtered

    lap_options = filtered.sort_values("max_anomaly_score", ascending=False)
    lap_labels = {
        row.LapUID: f"L{row.LapNumber} · score {row.max_anomaly_score:.2f}"
        for row in lap_options.itertuples()
    }
    lap_uid = _selectbox(c4, txt.FILTRO_LAP, list(lap_labels.keys()), "lap_uid")

    lap_scores = scores.loc[scores["LapUID"].astype(str) == str(lap_uid)].copy()
    lap_scores = lap_scores.sort_values("anomaly_score", ascending=False)
    sample_options = lap_scores["SampleInLap"].dropna().astype(int).tolist()
    sample_in_lap = _selectbox(
        c5,
        txt.FILTRO_ANOMALIA,
        sample_options,
        "sample_in_lap",
        help_text="Anomalías ordenadas por score descendente.",
    )

    return {
        "year": year,
        "gp": gp,
        "driver": driver,
        "lap_uid": lap_uid,
        "sample_in_lap": sample_in_lap,
    }


# Mantener nombre antiguo para no romper imports
seleccionar_contexto = filtros_horizontales
```

- [ ] **2.4 Reescribir `app.py` con el nuevo layout**

```python
"""Entrypoint Streamlit del dashboard de anomalias."""

import streamlit as st
import pandas as pd

from src.dashboard import components, copy as txt, data, selectors, styles


@st.cache_data(show_spinner=False)
def _cargar_anomaly_scores():
    return data.cargar_anomaly_scores()

# ... (resto de funciones cache_data igual que antes)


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

    # === Zona A: vuelta + muestra ===
    st.divider()
    st.markdown(f'<div class="section-title">{txt.ZONA_A_TITULO}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-caption">{txt.ZONA_A_CAPTION}</div>', unsafe_allow_html=True)
    col_circuit, col_score = st.columns([1.7, 1])
    with col_circuit:
        components.panel_circuito(telemetry, sample_in_lap)
    with col_score:
        components.panel_score(lap_scores, sample_in_lap, thresholds)

    # === Zona B: telemetría ===
    st.divider()
    st.markdown(f'<div class="section-title">{txt.ZONA_C_TITULO_TELEMETRIA}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-caption">{txt.ZONA_C_CAPTION_TELEMETRIA}</div>', unsafe_allow_html=True)
    components.panel_telemetria(telemetry, sample_in_lap, thresholds, telemetry_ref)

    # === Zona C: SHAP + métricas ===
    st.divider()
    col_shap, col_metrics = st.columns([1.4, 1])
    with col_shap:
        st.markdown(f'<div class="section-title">{txt.ZONA_C_TITULO_SHAP}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="section-caption">{txt.ZONA_C_CAPTION_SHAP}</div>', unsafe_allow_html=True)
        components.panel_explicabilidad(shap_local, shap_summary)
    with col_metrics:
        st.markdown(f'<div class="section-title">{txt.ZONA_C_TITULO_METRICAS}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="section-caption">{txt.ZONA_C_CAPTION_METRICAS}</div>', unsafe_allow_html=True)
        components.panel_metricas(metrics, thresholds, scores, metadata)


if __name__ == "__main__":
    main()
```

- [ ] **2.5 Añadir `cabecera` en `components.py` (sustituye `header`)**

```python
def cabecera(metadata: dict, thresholds: dict) -> None:
    from src.dashboard import copy as txt
    model_name = metadata.get("best_model_name") or thresholds.get("model_name") or "unknown"
    st.markdown(
        f"""
        <div class="f1-header">
          <h1 class="f1-title">{txt.TITULO}</h1>
          <div class="f1-caption">{txt.SUBTITULO} · modelo activo: <span class="accent">{model_name}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
```

Mantener `header()` antigua como alias deprecado o eliminarla — preferir eliminarla y actualizar imports.

- [ ] **2.6 Añadir `panel_score` (placeholder hasta fase 3)**

Por ahora, `panel_score` se queda llamando al `panel_anomalia` antiguo. La fase 3 lo reemplaza con el gauge.

```python
def panel_score(scores: pd.DataFrame, sample_in_lap: int | None, thresholds: dict) -> None:
    panel_anomalia(scores, sample_in_lap, thresholds)  # provisional, fase 3
```

- [ ] **2.7 Verificación visual y tests**

```bash
uv run python -m unittest tests.test_dashboard_data -v
uv run streamlit run app.py
```

Esperado al refrescar: header con título grande, 3 KPIs hero, fila de 5 filtros, 3 zonas verticales separadas por divisores. Sidebar oculto.

- [ ] **2.8 Commit**

```bash
git add app.py src/dashboard/components.py src/dashboard/selectors.py src/dashboard/data.py tests/test_dashboard_data.py
git commit -m "feat(dashboard): layout en 3 zonas sin sidebar y KPIs hero"
```

---

## Fase 3: Score gauge — el hero del panel de muestra

**Objetivo:** Reemplazar la lista de 9 filas key-value por un gauge visual que responde de un vistazo "¿es esta muestra anómala? ¿cuánto?".

**Files:**
- Modify: `src/dashboard/charts.py` — añadir `crear_gauge_score`
- Modify: `src/dashboard/components.py` — reescribir `panel_score`
- Modify: `tests/test_dashboard_charts.py` — test de existencia del trace

- [ ] **3.1 Añadir `crear_gauge_score` en `charts.py`**

```python
def crear_gauge_score(
    score: float,
    threshold: float,
    warning_threshold: float | None,
    severity: str,
) -> go.Figure:
    """Gauge con bandas verde/amarillo/rojo según thresholds."""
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
            number={"font": {"color": TOKENS["text"], "size": 38}, "valueformat": ".3f"},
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
                    {"range": [warning, threshold], "color": "rgba(217, 164, 65, 0.20)"},
                    {"range": [threshold, max_axis], "color": "rgba(179, 38, 30, 0.22)"},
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
```

- [ ] **3.2 Reescribir `panel_score` en `components.py`**

```python
def panel_score(scores: pd.DataFrame, sample_in_lap: int | None, thresholds: dict) -> None:
    from src.dashboard import charts, copy as txt

    if scores.empty or sample_in_lap is None:
        empty_state("Sin muestra seleccionada", "Selecciona una anomalía en los filtros.")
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

    st.plotly_chart(
        charts.crear_gauge_score(score, float(threshold or 0.0), warning, severity),
        use_container_width=True,
        config={"displayModeBar": False},
    )
    st.markdown(
        f'<div style="text-align:center;margin-top:-1rem;">'
        f'{severity_badge(severity)}'
        f'</div>',
        unsafe_allow_html=True,
    )

    # 3 KPIs compactos debajo del gauge: error real, predicción, sample
    sub = st.columns(3)
    items = [
        (_format_signed(row.get("prediction_error")), "Prediction error"),
        (_format_number(row.get("y_true")), "y_true"),
        (_format_number(row.get("y_hat")), "y_hat"),
    ]
    for col, (value, label) in zip(sub, items):
        with col:
            st.markdown(
                f'<div style="text-align:center;">'
                f'<div class="metric-number">{value}</div>'
                f'<div class="metric-label">{label}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
```

- [ ] **3.3 Test mínimo del gauge**

Añadir en `tests/test_dashboard_charts.py`:

```python
def test_crear_gauge_score_devuelve_indicator(self):
    fig = charts.crear_gauge_score(score=0.5, threshold=0.4, warning_threshold=0.25, severity="high")
    self.assertEqual(len(fig.data), 1)
    self.assertEqual(fig.data[0].type, "indicator")
    self.assertEqual(fig.data[0].value, 0.5)
```

Run: `uv run python -m unittest tests.test_dashboard_charts -v`
Esperado: PASS.

- [ ] **3.4 Verificación visual**

`uv run streamlit run app.py`. La columna derecha de la zona A muestra un gauge con aguja, bandas de color, número grande, badge de severidad debajo, y 3 KPIs (prediction_error, y_true, y_hat).

- [ ] **3.5 Commit**

```bash
git add src/dashboard/charts.py src/dashboard/components.py tests/test_dashboard_charts.py
git commit -m "feat(dashboard): gauge visual de anomaly score con bandas"
```

---

## Fase 4: Captions y tooltips de glosario en cada panel

**Objetivo:** Que cada término técnico (anomaly_score, threshold, SHAP, RMSE, etc.) tenga tooltip explicativo. Los `section-caption` ya están en fase 2; ahora añadimos tooltips a métricas concretas.

**Files:**
- Modify: `src/dashboard/components.py`

- [ ] **4.1 Helper `tooltip_label`**

```python
def tooltip_label(label: str, glossary_key: str) -> str:
    """Devuelve HTML con label + icono ℹ que muestra la entrada del glosario."""
    from src.dashboard import copy as txt
    explanation = txt.GLOSARIO.get(glossary_key, "")
    return (
        f'<span title="{explanation}">{label} '
        f'<span class="accent" style="font-size:11px;cursor:help;">ⓘ</span></span>'
    )
```

- [ ] **4.2 Aplicar tooltips en KPIs hero, panel_score, panel_metricas**

En `kpis_hero`, envolver "Tasa de anomalías" con `tooltip_label(txt.KPI_TASA, "anomaly_score")`.
En `panel_score` columnas KPI, envolver "Prediction error", "y_true", "y_hat" con `tooltip_label(...)` usando las claves correspondientes.
En `panel_metricas`, envolver "RMSE" y "MAE" con tooltips.

Ejemplo de uso en `panel_score`:

```python
items = [
    (_format_signed(row.get("prediction_error")), tooltip_label("Prediction error", "prediction_error")),
    (_format_number(row.get("y_true")), tooltip_label("y_true", "y_true")),
    (_format_number(row.get("y_hat")), tooltip_label("y_hat", "y_hat")),
]
```

(El label ya es HTML, así que se inserta directo en el `<div class="metric-label">`.)

- [ ] **4.3 Verificación visual**

Refrescar dashboard. Cada label técnico tiene un ⓘ rojo al lado. Hover muestra la explicación nativa del browser (`title=`).

- [ ] **4.4 Commit**

```bash
git add src/dashboard/components.py
git commit -m "feat(dashboard): tooltips de glosario en términos técnicos"
```

---

## Fase 5: Telemetría rediseñada — 4 paneles, error aislado

**Objetivo:** Separar `prediction_error` (lo que importa para detectar anomalías) de `y_true` vs `y_hat` (debugging del modelo). Aumentar altura. Eliminar overlay confuso.

**Files:**
- Modify: `src/dashboard/charts.py:191-385` — reescribir `crear_grafico_telemetria`

- [ ] **5.1 Reescribir `crear_grafico_telemetria` con 4 filas**

Estructura nueva:
- Fila 1 (peso 0.27): Speed + RPM (dual-axis).
- Fila 2 (peso 0.20): Throttle + Brake.
- Fila 3 (peso 0.27): Prediction error con bandas de threshold y línea cero. **Solo prediction_error, sin y_true ni y_hat.**
- Fila 4 (peso 0.26): y_true vs y_hat (debug del modelo, separados del error).

Altura total: 640px.

```python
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

    # Fila 1: Speed + RPM
    if "Speed" in telemetry.columns:
        fig.add_trace(
            go.Scattergl(
                x=telemetry[x_column], y=telemetry["Speed"],
                mode="lines", line={"color": TOKENS["cyan_muted"], "width": 1.8},
                name="Speed",
            ),
            row=1, col=1, secondary_y=False,
        )
    if "RPM" in telemetry.columns:
        fig.add_trace(
            go.Scattergl(
                x=telemetry[x_column], y=telemetry["RPM"],
                mode="lines", line={"color": TOKENS["text_muted"], "width": 1.0},
                name="RPM",
            ),
            row=1, col=1, secondary_y=True,
        )

    # Fila 2: Throttle + Brake
    if "Throttle" in telemetry.columns:
        fig.add_trace(
            go.Scattergl(
                x=telemetry[x_column], y=telemetry["Throttle"],
                mode="lines", line={"color": TOKENS["text"], "width": 1.4},
                name="Throttle",
            ),
            row=2, col=1,
        )
    if "Brake" in telemetry.columns:
        fig.add_trace(
            go.Scattergl(
                x=telemetry[x_column], y=telemetry["Brake"],
                mode="lines", line={"color": TOKENS["warning"], "width": 1.4},
                name="Brake",
            ),
            row=2, col=1,
        )

    # Fila 3: prediction_error solo
    if "prediction_error" in telemetry.columns:
        fig.add_trace(
            go.Scattergl(
                x=telemetry[x_column], y=telemetry["prediction_error"],
                mode="lines", line={"color": TOKENS["danger"], "width": 1.8},
                name="Prediction error",
            ),
            row=3, col=1,
        )
    threshold = (thresholds or {}).get("threshold")
    if threshold is not None:
        t = float(threshold)
        fig.add_hline(y=t, row=3, col=1, line_dash="dot", line_color=TOKENS["warning"])
        fig.add_hline(y=-t, row=3, col=1, line_dash="dot", line_color=TOKENS["warning"])
        fig.add_hrect(y0=-t, y1=t, row=3, col=1,
                      fillcolor=TOKENS["surface_3"], opacity=0.35, line_width=0)
    fig.add_hline(y=0, row=3, col=1, line_color=TOKENS["text_dim"], opacity=0.45)

    # Fila 4: y_true vs y_hat
    if "y_true" in telemetry.columns:
        fig.add_trace(
            go.Scattergl(
                x=telemetry[x_column], y=telemetry["y_true"],
                mode="lines", line={"color": TOKENS["text"], "width": 1.3},
                name="y_true (real)",
            ),
            row=4, col=1,
        )
    if "y_hat" in telemetry.columns:
        fig.add_trace(
            go.Scattergl(
                x=telemetry[x_column], y=telemetry["y_hat"],
                mode="lines", line={"color": TOKENS["ok"], "width": 1.3, "dash": "dot"},
                name="y_hat (predicho)",
            ),
            row=4, col=1,
        )

    # Anomaly shading en filas 1, 2, 3
    intervals = _obtener_intervalos_anomalias(telemetry, x_column)
    for x0, x1 in intervals:
        for r in (1, 2, 3):
            fig.add_vrect(x0=x0, x1=x1, row=r, col=1,
                          fillcolor=TOKENS["danger"], opacity=0.08, line_width=0)

    # Reference lap overlay (filas 1 y 2)
    if telemetry_referencia is not None and not telemetry_referencia.empty:
        ref_x = (telemetry_referencia[x_column]
                 if x_column in telemetry_referencia.columns
                 else telemetry_referencia.get("SampleInLap"))
        for col_name, row_num in [("Speed", 1), ("Throttle", 2), ("Brake", 2)]:
            if col_name in telemetry_referencia.columns and ref_x is not None:
                fig.add_trace(
                    go.Scattergl(
                        x=ref_x, y=telemetry_referencia[col_name],
                        mode="lines",
                        line={"color": TOKENS["text_dim"], "width": 1.0, "dash": "dot"},
                        name=f"Ref {col_name}", opacity=0.35, showlegend=False,
                    ),
                    row=row_num, col=1,
                )

    # Cursor de muestra seleccionada en las 4 filas
    if selected_sample is not None and "SampleInLap" in telemetry.columns:
        selected = telemetry.loc[telemetry["SampleInLap"].astype(int) == int(selected_sample)]
        if not selected.empty:
            selected_x = selected.iloc[0][x_column]
            for r in (1, 2, 3, 4):
                fig.add_vline(x=selected_x, row=r, col=1,
                              line_color=TOKENS["accent"], line_dash="dot", line_width=1.5)

    fig.update_xaxes(
        title_text="Distance (m)" if x_column == "Distance" else "Sample in lap",
        gridcolor=TOKENS["surface_3"], zeroline=False,
    )
    fig.update_yaxes(gridcolor=TOKENS["surface_3"], zeroline=False)
    return _aplicar_layout_base(fig, height=640)
```

- [ ] **5.2 Actualizar test de telemetría**

En `tests/test_dashboard_charts.py`, si existe un test que asume 3 filas, actualizarlo a 4 filas. Si no existe, añadir:

```python
def test_telemetria_tiene_4_subplots(self):
    df = pd.DataFrame({
        "Distance": [0, 1, 2], "SampleInLap": [0, 1, 2],
        "Speed": [100, 110, 120], "Throttle": [0.5, 0.6, 0.7],
        "Brake": [0, 0, 0], "RPM": [10000, 11000, 12000],
        "prediction_error": [0.1, -0.2, 0.5],
        "y_true": [10.0, 11.0, 12.0], "y_hat": [10.1, 10.8, 12.5],
    })
    fig = charts.crear_grafico_telemetria(df, thresholds={"threshold": 0.4})
    # 4 subplots → 4 ejes y (más secondary_y de fila 1)
    self.assertGreaterEqual(len([k for k in fig.layout if k.startswith("yaxis")]), 4)
```

Run: `uv run python -m unittest tests.test_dashboard_charts -v`
Esperado: PASS.

- [ ] **5.3 Verificación visual**

Refrescar. La telemetría debe ocupar más alto, con 4 paneles. El panel "Prediction error" se ve limpio sin las líneas de y_true/y_hat encima. El último panel muestra y_true vs y_hat por separado.

- [ ] **5.4 Commit**

```bash
git add src/dashboard/charts.py tests/test_dashboard_charts.py
git commit -m "feat(dashboard): telemetría en 4 paneles, error aislado"
```

---

## Fase 6: Mapa de circuito — leyenda visible y render limpio

**Objetivo:** Arreglar el render segmentado que crea 100+ traces y añadir una leyenda visible (qué significa cada color, dónde están S1/S2/S3).

**Files:**
- Modify: `src/dashboard/charts.py:77-188` — reescribir `crear_mapa_circuito`

- [ ] **6.1 Reescribir `crear_mapa_circuito` con 2 traces base + markers**

En lugar de un trace por cada 3 puntos, usar:
- Trace 1: línea gris base de toda la vuelta.
- Trace 2: scatter con `marker.color` por punto coloreado por error absoluto (más rápido y conecta mejor).
- Markers de severity warning/high (ya estaban).
- Punto seleccionado.

```python
def crear_mapa_circuito(
    telemetry: pd.DataFrame, selected_sample: int | None = None
) -> go.Figure:
    fig = go.Figure()
    if telemetry.empty or not {"X", "Y"} <= set(telemetry.columns):
        return _aplicar_layout_base(fig, height=560)

    plot_data = telemetry.dropna(subset=["X", "Y"]).copy()
    if plot_data.empty:
        return _aplicar_layout_base(fig, height=560)

    # Línea base gris (toda la vuelta)
    fig.add_trace(
        go.Scatter(
            x=plot_data["X"], y=plot_data["Y"],
            mode="lines",
            line={"color": TOKENS["surface_3"], "width": 9},
            hoverinfo="skip", showlegend=False,
        )
    )

    # Puntos coloreados por error absoluto (heatmap continuo)
    errors = plot_data["prediction_error"].abs() if "prediction_error" in plot_data.columns else None
    if errors is not None and errors.notna().any():
        fig.add_trace(
            go.Scatter(
                x=plot_data["X"], y=plot_data["Y"],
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
                        "title": {"text": "│error│", "font": {"color": TOKENS["text_muted"], "size": 11}},
                        "tickfont": {"color": TOKENS["text_dim"], "size": 10},
                        "thickness": 8, "len": 0.6,
                        "outlinewidth": 0,
                    },
                },
                hovertemplate="Error %{marker.color:.3f}<extra></extra>",
                showlegend=False,
            )
        )

    # Markers de severidad warning/high
    for severity, size in [("warning", 11), ("high", 14)]:
        subset = plot_data.loc[plot_data.get("severity", "") == severity]
        if subset.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=subset["X"], y=subset["Y"],
                mode="markers",
                marker={
                    "size": size,
                    "color": SEVERITY_COLORS[severity],
                    "line": {"color": TOKENS["bg"], "width": 1.5},
                    "symbol": "circle-open" if severity == "warning" else "circle",
                },
                name=severity,
                customdata=(
                    subset[["SampleInLap", "Distance", "prediction_error", "anomaly_score", "severity"]]
                    .fillna("").to_numpy()
                    if {"SampleInLap", "Distance", "prediction_error", "anomaly_score", "severity"} <= set(subset.columns)
                    else None
                ),
                hovertemplate=(
                    "Sample %{customdata[0]}<br>Distance %{customdata[1]}<br>"
                    "Error %{customdata[2]}<br>Score %{customdata[3]}<br>"
                    "Severity %{customdata[4]}<extra></extra>"
                ),
            )
        )

    # Punto seleccionado (rojo F1)
    if selected_sample is not None and "SampleInLap" in plot_data.columns:
        selected = plot_data.loc[plot_data["SampleInLap"].astype(int) == int(selected_sample)]
        if not selected.empty:
            fig.add_trace(
                go.Scatter(
                    x=selected["X"], y=selected["Y"],
                    mode="markers",
                    marker={
                        "size": 20,
                        "color": TOKENS["accent"],
                        "line": {"color": TOKENS["text"], "width": 2.5},
                    },
                    name="Seleccionada", hoverinfo="skip",
                )
            )

    fig.update_xaxes(visible=False, scaleanchor="y", scaleratio=1)
    fig.update_yaxes(visible=False)
    fig.update_layout(
        dragmode=False,
        xaxis_fixedrange=True, yaxis_fixedrange=True,
        legend={"font": {"color": TOKENS["text_muted"], "size": 11},
                "bgcolor": "rgba(0,0,0,0)"},
    )
    return _aplicar_layout_base(fig, height=560)
```

- [ ] **6.2 Test del mapa**

Actualizar / añadir en `tests/test_dashboard_charts.py`:

```python
def test_mapa_circuito_usa_pocos_traces(self):
    df = pd.DataFrame({
        "X": list(range(20)), "Y": list(range(20)),
        "SampleInLap": list(range(20)),
        "Distance": list(range(20)),
        "prediction_error": [0.1] * 20,
        "anomaly_score": [0.1] * 20,
        "severity": ["normal"] * 20,
    })
    fig = charts.crear_mapa_circuito(df)
    # base + markers heatmap = 2 traces base, sin recorrer 100+
    self.assertLessEqual(len(fig.data), 5)
```

Run: `uv run python -m unittest tests.test_dashboard_charts -v`
Esperado: PASS.

- [ ] **6.3 Verificación visual**

Refrescar. El mapa debe cargar más rápido, mostrar una línea gris base nítida con puntos coloreados de verde→rojo según el error, una colorbar a la derecha, círculos abiertos amarillos en `warning`, sólidos rojos en `high`, y el punto seleccionado en rojo F1 con borde blanco.

- [ ] **6.4 Commit**

```bash
git add src/dashboard/charts.py tests/test_dashboard_charts.py
git commit -m "feat(dashboard): mapa de circuito con render limpio y colorbar"
```

---

## Fase 7 (opcional): Top vueltas anómalas dentro del layout

**Objetivo:** Reincorporar la lista "Top anomalous laps" que vivía en el sidebar, ahora como tabla compacta en zona A o como tab.

**Files:**
- Modify: `app.py` — añadir bloque o tab
- Modify: `src/dashboard/components.py` — `panel_top_laps`

- [ ] **7.1 Componente `panel_top_laps` con `st.dataframe` y selección**

```python
def panel_top_laps(anomaly_by_lap: pd.DataFrame, scores: pd.DataFrame, year, gp, driver) -> None:
    from src.dashboard.data import obtener_top_anomalous_laps
    top = obtener_top_anomalous_laps(anomaly_by_lap, year, gp, driver, n=8)
    if top.empty:
        empty_state("Sin vueltas anómalas", "Cambia los filtros.")
        return
    display = top.copy()
    if "max_anomaly_score" in display.columns:
        display["max_anomaly_score"] = display["max_anomaly_score"].round(3)
    event = st.dataframe(
        display, use_container_width=True, hide_index=True,
        on_select="rerun", selection_mode="single-row",
    )
    if event and event.selection and event.selection.rows:
        idx = event.selection.rows[0]
        selected_lap_uid = str(display.iloc[idx]["LapUID"])
        st.session_state["lap_uid"] = selected_lap_uid
        lap_scores = scores.loc[scores["LapUID"].astype(str) == selected_lap_uid]
        if not lap_scores.empty and "SampleInLap" in lap_scores.columns:
            top_sample = lap_scores.sort_values("anomaly_score", ascending=False).iloc[0]["SampleInLap"]
            st.session_state["sample_in_lap"] = int(top_sample)
        st.rerun()
```

- [ ] **7.2 Integrar en zona A como tab**

En `app.py`, dentro de `col_circuit`, usar `st.tabs(["Mapa", "Top vueltas"])`. La pestaña "Top vueltas" llama a `panel_top_laps`.

- [ ] **7.3 Verificación + commit**

```bash
git add app.py src/dashboard/components.py
git commit -m "feat(dashboard): tab de top vueltas anómalas en zona A"
```

---

## Self-review

- **Spec coverage:** las 3 zonas narrativas (vuelta+muestra, telemetría, SHAP+métricas) están implementadas en fase 2 y reforzadas en fases 3-6. KPIs hero en fase 2. Tooltips de glosario en fase 4. Mapa limpio en fase 6.
- **Placeholders:** ninguno. Todos los snippets son código completo o describen exactamente qué reemplazar.
- **Type consistency:** `panel_score` aparece como provisional en 2.6 y definitivo en 3.2 (mismo nombre y firma). `kpis_hero` y `cabecera` definidas en fase 2. `crear_gauge_score` añadida en 3.1, usada solo en 3.2.

## Riesgos y mitigaciones

- **Riesgo:** `tooltip_label` con `title=` HTML puede no escaparse bien si la entrada del glosario tiene comillas. Mitigación: las strings del glosario en `copy.py` no contienen comillas dobles.
- **Riesgo:** la fase 2 toca muchos archivos a la vez. Si algo se rompe, el dashboard puede no arrancar. Mitigación: verificar `uv run streamlit run app.py` antes del commit y tener `git stash` listo.
- **Riesgo:** la colorbar continua en el mapa de circuito puede saturarse si hay un outlier de error muy alto. Mitigación: opcional en fase 6.5 — usar `quantile(0.95)` como tope visual.
