# Auditoría del dashboard Streamlit

Fecha: 2026-05-03

Archivos revisados: `app.py`, `src/dashboard/` (data, charts, components, selectors, styles, copy), `tests/test_dashboard_*.py`.

---

## 1. Bugs

### 1.1 Test roto: `DashboardPaths` no existe

`tests/test_dashboard_data.py:15` referencia `data.DashboardPaths(root=...)` que no existe en `data.py`. El módulo usa `config.paths` directamente. El test falla con `AttributeError`.

**Solución**: Crear `DashboardPaths` como dataclass en `data.py` que acepte `root` y derive las mismas rutas que `PathConfig`, o refactorizar los loaders para aceptar un parámetro `paths` (inyección de dependencias) que por defecto sea `config.paths`. Esto permite tests con tmpdir sin tocar `config` global.

### 1.2 `cargar_telemetria_vuelta_referencia` no está cacheada

`app.py:85` llama a `data.cargar_telemetria_vuelta_referencia()` directamente, sin `@st.cache_data`. Cada rerun recalcula la búsqueda de vuelta de referencia y lee `final_dataset.parquet` desde disco sin cache. La función internamente llama a `cargar_telemetria_vuelta()` (la versión sin caché de Streamlit), no a la `_cargar_telemetria_vuelta` cacheada.

**Solución**: Extraer la lógica de lookup de vuelta referencia a una función pura, y cachear solo la carga de telemetría de la vuelta de referencia:

```python
@st.cache_data(show_spinner=False)
def _cargar_telemetria_vuelta_ref(lap_uid_ref: str):
    return data.cargar_telemetria_vuelta(lap_uid_ref)
```

Y en `app.py`, hacer el lookup del `lap_uid_ref` sin cache (es barato: filtrar un DataFrame pequeño ya en memoria), y luego llamar a la versión cacheada.

### 1.3 `_cargar_shap_local` carga el parquet completo cada vez

`data.py:228` lee `shap_local.parquet` entero y luego filtra por `LapUID` y `SampleInLap`. Aunque `app.py` cachea la función, el cache key es `(lap_uid, sample_in_lap)`. Si cambian los selectores, se carga el parquet completo de nuevo desde disco.

**Solución**: Cargar `shap_local.parquet` una vez con un cache separado y hacer el filtrado en memoria:

```python
@st.cache_data(show_spinner=False)
def _cargar_shap_local_full():
    return data._leer_parquet(config.paths.explainability_dir / "shap_local.parquet")

@st.cache_data(show_spinner=False)
def _cargar_shap_local(lap_uid: str, sample_in_lap: int):
    full = _cargar_shap_local_full()
    if full.empty:
        return pd.DataFrame()
    mask = (full["LapUID"].astype(str) == str(lap_uid)) & (full["SampleInLap"].astype(int) == int(sample_in_lap))
    return full.loc[mask].sort_values("rank")
```

O usar pyarrow dataset con filtro pushdown (como hace `cargar_telemetria_vuelta`).

---

## 2. Problemas de rendimiento

### 2.1 Carga redundante de thresholds y scores dentro de funciones encadenadas

`cargar_anomaly_scores()` llama internamente a `cargar_thresholds()`. `cargar_anomaly_by_lap()` llama a `cargar_anomaly_scores()` que a su vez llama a `cargar_thresholds()`. En `app.py`, las tres se cargan por separado con cache, pero las llamadas internas de `data.py` bypassan el cache de Streamlit.

En la primera carga, `thresholds.json` se lee 3 veces desde disco. No es grave (es un JSON pequeño), pero es una evidencia de que `data.py` no fue diseñado para usarse con cache externo.

**Solución**: Refactorizar `data.py` para que las funciones públicas no llamen a otras funciones de carga, sino que acepten los datos ya cargados como parámetros. Que `app.py` orqueste la carga y pase los artefactos donde haga falta:

```python
# app.py (cacheado)
scores = _cargar_anomaly_scores()
# en lugar de:
#   anomaly_by_lap = data.cargar_anomaly_by_lap()
# hacer:
#   anomaly_by_lap = data.normalizar_anomaly_by_lap(raw_laps, scores)
```

### 2.2 `cargar_anomaly_scores` lee un parquet de 14 MB y normaliza cada vez

`anomaly_scores.parquet` pesa ~14 MB. `cargar_anomaly_scores()` lo lee entero y luego aplica `normalizar_anomaly_scores()`. La normalización es barata, pero la carga no está optimizada (no usa pyarrow dataset con columnas seleccionadas).

**Solución**: Ya se usa `_leer_parquet` con `columns=ANOMALY_SCORE_COLUMNS`, lo cual es correcto. Verificar que pyarrow haga projection pushdown (sí lo hace con `pd.read_parquet(columns=...)`). Este punto está bien, solo verificar que la lista de columnas es minimal.

---

## 3. Inconsistencias de lenguaje (español/inglés)

### 3.1 Textos hardcodeados en inglés en `components.py`

Estas cadenas están en inglés dentro de componentes, sin pasar por `copy.py`:

- Línea 89: `"Sin score"` / `"Esta muestra no tiene anomaly score."`
- Línea 146: `"Model metrics"`
- Línea 148: `"No model metrics found."` / `"Run the training phase first."`
- Línea 212-213: `"Circuit anomaly map"`
- Línea 214: `"No telemetry found."` / `"Run the dataset build phase first."`
- Línea 218: `"No telemetry coordinates available for this lap."` / `"Telemetry charts remain available."`
- Línea 269: `"Sin vueltas anómalas"` / `"Cambia los filtros."`

**Solución**: Mover todos estos textos a `copy.py` y referenciarlos desde componentes. Esto permite unificar el idioma y facilita futuras traducciones.

### 3.2 Labels de gráficos en inglés que deberían ir en `copy.py`

`charts.py` hardcodea:
- `"Speed & RPM"`, `"Throttle & Brake"`, `"Prediction error"`, `"Predicción vs realidad (y_true / y_hat)"` (líneas 256-259) — los primeros en inglés, el último mezclado.
- `"Distance (m)"` (línea 409)
- `"│error│"` (línea 169)
- `"Circuit anomaly map"` no aparece en charts.py pero sí en components.py.

**Solución**: Crear un diccionario `LABELS` en `copy.py` con todas las etiquetas de gráficos y usarlas desde `charts.py`.

### 3.3 Zona B sin uso efectivo

`copy.py` define `ZONA_B_TITULO` y `ZONA_B_CAPTION` (líneas 26-29) pero nunca se usan en `app.py`. La "Zona B" del diseño original (score de la muestra) se renderiza dentro de la Zona A sin título/caption propio.

**Solución**: Usar `ZONA_B_TITULO` y `ZONA_B_CAPTION` en el panel de score, o eliminarlos si se decide que el score no tiene zona propia.

---

## 4. Código muerto

### 4.1 Funciones de `data.py` nunca llamadas desde el dashboard

- `cargar_top_anomalous_samples()` (línea 198-200): nunca se usa. El dashboard usa `obtener_top_anomalous_laps()` con filtrado en vivo.
- `cargar_shap_global()` (línea 222-223): nunca se usa. No hay vista de importancia global de features.

### 4.2 Textos de `copy.py` nunca usados

- `ZONA_B_TITULO` (línea 26)
- `ZONA_B_CAPTION` (línea 27-29)
- `EMPTY_NO_LAP` (línea 51)
- `EMPTY_NO_TELEMETRY` (línea 52)

### 4.3 CSS nunca aplicado

`styles.py` define clases CSS que no se usan en ningún componente:

- `.sidebar-kpi` / `.sidebar-kpi-value` / `.sidebar-kpi-label` (líneas 148-165): el sidebar está colapsado y los KPIs están en la zona hero horizontal.
- `.top-laps-header` (líneas 166-175): `panel_top_laps` usa `st.dataframe`, no este header.
- `.row-kv` (líneas 114-128): nunca aplicado.

**Solución**: Eliminar CSS muerto o implementar los componentes que lo usan.

---

## 5. Mejoras de funcionalidad

### 5.1 Vista global / overview ausente

El dashboard carece de una vista de resumen global. Existen artefactos no explotados:

- `anomaly_by_driver.parquet` — ranking de pilotos por anomalía
- `anomaly_by_gp.parquet` — ranking de GPs por anomalía
- `drift_events.json` — eventos de drift temporal
- `anomaly_summary.json` — resumen global

**Propuesta**: Añadir una pestaña o sección "Overview" con:
- Tabla resumen de anomalías por GP y piloto
- Timeline de scores medios por sesión
- Eventos de drift detectados (ADWIN)
- Distribución del score de anomalía (histograma)

Estos datos ya están disponibles en disco, solo falta renderizarlos.

### 5.2 SHAP global no explotado

`cargar_shap_global()` ya lee `shap_global.parquet`, pero no se visualiza. Un bar plot de importancia media absoluta por feature completaría la vista de explicabilidad.

**Propuesta**: Añadir un panel de SHAP global en la zona de métricas/explicabilidad, o como tab dentro del panel de SHAP.

### 5.3 Sin feedback visual de carga

Todas las funciones cacheadas usan `show_spinner=False`. En la primera carga (14 MB de scores + telemetría pesada), el dashboard aparece congelado sin feedback.

**Solución**: Usar `st.spinner("Cargando datos...")` como contexto en `main()`, o habilitar el spinner en las funciones de carga pesada.

### 5.4 Selección de fila en `panel_top_laps` no sincroniza filtros

`components.py:282-294`: al seleccionar una fila en `st.dataframe`, se setea `st.session_state["lap_uid"]` y `st.session_state["sample_in_lap"]` directamente. Esto no actualiza los selectboxes de Year/GP/Driver, dejando los filtros en un estado inconsistente (los filtros dicen una vuelta, los selectboxes otro GP/año).

**Solución**: Al seleccionar una fila en el top, derivar el año/GP/driver del `anomaly_by_lap` correspondiente y setear también `st.session_state["year"]`, `st.session_state["gp"]`, `st.session_state["driver"]` para que los selectboxes se sincronicen.

### 5.5 Sin opción de descarga

No hay forma de exportar datos (CSV/Parquet) del dashboard. Un usuario que quiera analizar fuera necesitaría ir a los artefactos de disco.

**Propuesta**: Añadir `st.download_button` en paneles clave (scores de la vuelta, métricas del modelo, detalles SHAP).

### 5.6 El histograma de sectors es una aproximación por terciles

`charts.py:450-526`: `crear_barra_sectores` divide la distancia en 3 tercios iguales como aproximación de S1/S2/S3. La F1 divide sectores por líneas de timing oficiales, no por tercios.

**Propuesta**: Si se dispone de información de sectores oficiales, usarla. Si no, renombrar a "T1/T2/T3" (tercilos) en vez de "S1/S2/S3" (sectores) para no confundir.

### 5.7 Situación sin datos de SHAP

Cuando `shap_summary["status"] == "skipped"`, se muestra un mensaje genérico. Cuando SHAP no se ha ejecutado, se muestra `EMPTY_NO_SHAP`. No hay nada intermedio que guíe al usuario sobre qué hacer.

**Solución**: Añadir mensajes más específicos: "SHAP no disponible para este modelo (solo modelos basados en árboles)", "Ejecuta `main.py` con `pipeline.run_explainability = True`", etc.

---

## 6. Mejoras de diseño y UX

### 6.1 Filtros sin contexto

Los 5 selectboxes están en una fila horizontal sin encabezado. Un usuario nuevo no sabe qué está filtrando ni el orden de dependencia.

**Propuesta**: Añadir un `st.markdown` con `ZONA_FILTROS_TITULO` antes de los selectboxes, o al menos un `<div class="section-caption">` migrado a `copy.py`.

### 6.2 El gauge de score no tiene rango dinámico claro

`crear_gauge_score` calcula `max_axis = max(threshold * 1.6, score * 1.15, threshold + 0.01)`. Cuando el score es muy alto, el gauge se expande tanto que las bandas verde/amarillo se vuelven invisibles. Cuando el score es bajo, el gauge desperdicia espacio.

**Propuesta**: Fijar un rango máximo razonable (p.ej. percentil 99 del score global) y usar ese como `max_axis`, con zoom controlado.

### 6.3 Telemetría sin leyenda clara para vuelta de referencia

La línea de referencia (vuelta limpia del mismo piloto) aparece como una línea punteada gris sin label identificable salvo en el hover.

**Propuesta**: Añadir un texto o leyenda explícita "Vuelta de referencia (mejor vuelta limpia)" en el caption de la zona de telemetría, o como trace legend.

### 6.4 `page_icon` usa un emoji

`app.py:53`: `page_icon="🏎"`. Funciona, pero el estilo del dashboard es oscuro y minimalista. Un icono F1 simple (SVG/PNG en color accent) se alinearía mejor con el diseño.

### 6.5 Sin responsive mínimo

El layout usa `st.columns` con ratios fijos ([1.7, 1], [1.4, 1]). En pantallas estrechas, las columnas se comprimen hasta lo ilegible.

**Solución**: Considerar `st.tabs` como alternativa para móviles, o al menos ajustar los ratios con base en `st.session_state` si se detecta viewport pequeño.

---

## 7. Calidad de código y mantenibilidad

### 7.1 `data.py` acoplado a `config` global

Todas las funciones de carga usan `config.paths.xxx_dir` directamente, sin inyección. Esto impide tests unitarios limpios y obliga a parchear `config` o crear falsos artefactos.

**Propuesta**: Añadir un parámetro `paths` por defecto a `config.paths` en cada función pública:

```python
def cargar_thresholds(paths=None):
    paths = paths or config.paths
    return _leer_json(paths.anomaly_dir / "thresholds.json")
```

### 7.2 `normalizar_anomaly_scores` y `normalizar_anomaly_by_lap` son mantedores de contrato

Estas funciones existen para compatibilidad hacia atrás con artefactos antiguos. Si el pipeline se ha estabilizado y los artefactos siempre tienen las columnas nuevas, se pueden simplificar.

**Propuesta**: Verificar si todos los artefactos existentes ya tienen las columnas derivadas. Si sí, mover las normalizaciones a un script de migración onetime y simplificar `data.py`.

### 7.3 Tipo de `severity` inconsistente

En `components.py:99`, `severity` se convierte a `str(... or "normal").lower()`. En `data.py:129`, `severity` se mapea desde booleanos. En `charts.py:138`, el badge asume `{"normal", "warning", "high"}`. El contrato de qué valores puede tomar `severity` no está documentado ni tipado.

**Propuesta**: Defenir un `Literal["normal", "warning", "high"]` o un `Enum` para `severity` y usarlo en todo el código.

### 7.4 Imports circulares evitados con import local

`components.py` importa `copy` y `data` dentro de funciones (líneas 17, 34, 51, 179, 261) para evitar imports circulares. Esto es un smell de que la estructura de módulos no está clara.

**Solución**: Extraer constantes puras de `copy.py` (que no dependen de nada) a un nivel de módulo sin import circular. Revisar si realmente lo son: `copy.py` no importa de `components.py`, así que el import local en `components.py` no es necesario. Se puede cambiar a un import de nivel de módulo.

### 7.5 Tests del dashboard no testean Streamlit

Los tests actuales solo testean funciones de `data.py` y `charts.py`. No hay tests de `components.py` ni `selectors.py` (que dependen de `st.session_state`). Testear Streamlit es posible con `streamlit-testing-lib` o refactorizando la lógica para que sea agnóstica al framework.

---

## 8. Resumen de prioridad

| Prioridad | Item | Impacto |
|-----------|------|---------|
| Alta | 1.1 Test roto `DashboardPaths` | Tests no pasan |
| Alta | 1.2 Referencia no cacheada | Reruns lentos |
| Alta | 5.4 Top laps no sincroniza filtros | Bug de UX |
| Media | 1.3 SHAP local carga parquet completo | Reruns lentos |
| Media | 3.1-3.3 Textos mezclados sin `copy.py` | Mantenibilidad |
| Media | 5.1 Vista global ausente | Utilidad baja sin ella |
| Media | 5.2 SHAP global no explotado | Feature fácil de añadir |
| Media | 4.1-4.3 Código muerto | Limpieza |
| Media | 7.1 Acoplamiento a config global | Testabilidad |
| Baja | 6.1 Filtros sin contexto | UX menor |
| Baja | 6.2 Gauge rango dinámico | Edge case visual |
| Baja | 7.2-7.5 Mantenibilidad | Deuda técnica |

---

## 9. Diseño visual y UX — mejoras propuestas

### 9.1 Jerarquía visual: el dashboard carece de scan pattern claro

El layout actual es una secuencia vertical de zonas con `st.divider()` entre ellas, sin agrupación visual. Un usuario que entra por primera vez debe escanear de arriba a abajo sin pistas de qué sección le importa.

**Propuesta**: Introducir un sistema de "cards" con fondo `surface_2` y borde sutil, agrupando contenido relacionado. La CSS ya tiene `.panel` definido pero nunca se usa. Aplicarlo:

```python
st.markdown('<div class="panel">', unsafe_allow_html=True)
# ... contenido del panel ...
st.markdown('</div>', unsafe_allow_html=True)
```

Esto da contraste visual entre zonas y permite scan rápido: "aquí está el mapa", "aquí el gauge", "aquí la telemetría".

### 9.2 Cabecera informativa incompleta

La cabecera muestra modelo activo pero pierde contexto de los datos:

- Sin indicación del dataset que se está visualizando (año, GP, piloto seleccionados).
- Sin indicación de cuándo se generaron los artefactos.
- Sin enlace o referencia al pipeline que produjo los datos.

**Propuesta**: Añadir una línea debajo del subtítulo con:

```
Dataset: 2023 · Monaco · VER · 5 vueltas | Artefactos generados: 2024-04-07 | Pipeline v1.0.0
```

Los datos para esto ya existen: los filtros seleccionados (`context`), `anomaly_summary.json` tiene timestamp, y `model_metadata.json` tiene `flow_version`.

### 9.3 Los 3 KPIs hero carecen de comparación contextual

Los KPIs muestran cifras absolutas sin referencia:

- "Muestras analizadas: 54,321" — ¿es mucho o poco? No hay comparación con el total del dataset.
- "Tasa de anomalías: 1.2%" — ¿el threshold está bien calibrado? No hay distribución visible.
- "Modelo activo: RandomForest · RMSE 0.342" — ¿es mejor o peor que el baseline?

**Propuesta**:

1. Añadir un mini-sparkline o barra de progreso debajo de cada KPI. Para la tasa de anomalías, una barra `bg:surface_3` con relleno proporcional al rate.
2. En el KPI de RMSE, mostrar el delta vs el segundo mejor modelo (ya está `metrics` con todos los modelos).
3. Añadir un cuarto KPI: "Vueltas anómalas" (count con severidad desglosada).

### 9.4 El gauge de score desperdicia espacio vertical y poca información

El gauge (`crear_gauge_score`) ocupa 240px de alto para mostrar un solo número. En un dashboard de monitorización, espacio vertical es caro.

**Propuesta**: Reemplazar el gauge por un compact metric card con barra horizontal de progreso:

```
┌──────────────────────────────────────────────────┐
│ anomaly_score  0.452                   [HIGH]    │
│ ▓▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░░░░░░░ threshold │
│                            0.317 ▲              │
│ prediction_error +0.138   y_true 12.34  y_hat 12.48 │
└──────────────────────────────────────────────────┘
```

Esto ocupa ~100px en vez de 240px y da toda la información de un vistazo: score, threshold, warning, severity, pred vs real.

### 9.5 El gráfico de telemetría es denso y ruidoso

Cuatro subplots de altura variable pero todos con `gridcolor=surface_3` hacen que la cuadrícula domine visualmente. Las líneas de referencia (threshold, zero line, anomaly shading) se solapan. No hay diferenciación clara entre la vuelta seleccionada y la de referencia más allá del tipo de línea.

**Propuesta**:

1. Reducir opacidad de la grid a `0.04` en vez de usar `surface_3` directamente.
2. Añadir una leyenda mini flotante o caption que diga "Línea continua = vuelta seleccionada · Punteada = referencia limpia".
3. El panel 4 (y_true vs y_hat) solo es útil para debug del modelo. Considerar ocultarlo por defecto en un `st.expander` o reemplazarlo por un scatter residuales vs predichos que es más informativo.
4. Los `vrect` de anomaly shading solapan las líneas de datos. Reducir opacidad a `0.05` y usar un borde superior de color para que se vea dónde empiezan las zonas anómalas.

### 9.6 El mapa del circuito no indica dirección ni info contextual

El mapa muestra coordenadas X-Y coloreadas por error, pero:

- No hay flecha de dirección de marcha.
- No hay labels de sectores reales (usa tercios como aproximación).
- No hay indicador de qué vuelta es ni quién conduce.
- Al hacer hover, solo muestra `Error X.XXX` sin unidades ni contexto.

**Propuesta**:

1. Añadir una flecha de dirección al inicio/vuelta (p.ej. un trace `marker="arrow"` en el primer/último punto).
2. Incluir en el hover: `{Speed:.0f} km/h · {Distance:.0f}m · Score {anomaly_score:.3f}`.
3. Añadir un caption debajo del mapa: "Lap 14 · VER · Monaco 2023 — muestra 23/67".
4. Si los sectores oficiales no están disponibles, renombrar S1/S2/S3 a T1/T2/T3 (tercios).
5. Considerar colorear el fondo de cada tercio con el error medio en ese tramo para dar contexto de "zona caliente".

### 9.7 La barra de filtros no guía al usuario

Cinco selectboxes en fila son funcionales pero carecen de:

- Encabezado que diga "Filtra los datos".
- Conteo de resultados ("42 vueltas · 127 anomalías").
- Indicador de qué filtros están activos.
- Botón de "Reset" para volver al estado inicial.

**Propuesta**:

```python
st.markdown(f'<div class="section-title">{txt.FILTROS_TITULO}</div>')
st.markdown(f'<div class="section-caption">{txt.FILTROS_CAPTION}</div>')
# ... selectboxes ...
count = len(filtered) if filtered is not None else 0
anomaly_count = int(filtered["anomaly_count"].sum()) if not filtered.empty else 0
st.caption(f"{count} vueltas · {anomaly_count} muestras anómalas")
```

Y un `st.button("Reset filtros")` que limpie session_state y fuerce rerun.

### 9.8 Top vueltas anómalas: el dataframe de Streamlit no encaja visualmente

`st.dataframe` con `on_select` funciona pero tiene un estilo genérico que choca con el diseño oscuro del dashboard. Las columnas como `LapUID`, `max_anomaly_score`, `max_severity` se muestran sin formato.

**Propuesta**:

1. Configurar `column_config` en el dataframe: `st.column_config.NumberColumn` con formato `%.3f` para scores, `st.column_config.TextColumn` ocultando LapUID, formato condicional para severity.
2. O mejor, reemplazar por una lista de cards HTML custom con severity badge, score prominente y mini info de la vuelta:

```
┌─────────────────────────────────────────┐
│ Lap 14 · VER     [HIGH]   score 4.521  │
│ Monaco 2023 · Monaco GP                │
└─────────────────────────────────────────┘
```

Esto se alinea con el sistema de tokens y badges existente.

### 9.9 Panel de métricas: solo muestra RMSE, MAE y tasa

El panel de métricas muestra 3 KPIs y luego una tabla sin formato. Hay espacio para más:

**Propuesta**:

1. Añadir R² como cuarto KPI (ya está en `model_results.csv`).
2. Añadir un mini chart: barras horizontales comparando modelos, con el activo resaltado en accent.
3. Highlight visual de la fila del modelo activo en la tabla (usar `column_config` con `st.column_config.NumberColumn` y un estilo condicional).
4. Añadir un selector para cambiar el modelo activo del dashboard (sin reentrenar, solo visualizar sus predicciones).

### 9.10 Panel SHAP: oportunidad perdida de contexto

El waterfall chart de SHAP local es correcto pero limitado:

- No hay SHAP global (importancia media por feature), aunque `cargar_shap_global()` ya existe.
- No hay conexión entre "esta feature empuja hacia arriba" y "su valor real era X" en el gráfico de telemetría.
- El caption "Explicado principalmente por Speed, RPM, Throttle" tendría más impacto si esas features se resaltaran en el gráfico de telemetría.

**Propuesta**:

1. Añadir SHAP global como tab o sección adicional (bar chart horizontal de importancia media).
2. Al seleccionar una muestra anómala, resaltar las top-3 features SHAP en el mapa y la telemetría (p.ej. borde más grueso en esas traces).
3. Incluir el valor real de cada feature en el tooltip del waterfall SHAP (ya hay `raw_feature_value` pero solo aparece en hover; moverlo a label visual).

### 9.11 Empty states sin call to action

Los empty states muestran texto plano pero no guía al usuario sobre qué hacer:

```
"No hay scores de anomalía cargados."
"Ejecuta la fase de entrenamiento con detección de anomalías activada."
```

**Propuesta**:

1. Añadir un icono visual (SVG inline o emoji) para dar feedback visual inmediato.
2. Si es posible, detectar si los artefactos existen pero están vacíos vs si no existen, y dar mensajes distintos.
3. Considerar un `st.info()` o `st.warning()` nativo en vez de HTML custom para los cases donde Streamlit ya ofrece un componente adecuado.

### 9.12 Sidebar colapsado pero con CSS muerto

El sidebar está colapsado (`initial_sidebar_state="collapsed"`) y el CSS define `.sidebar-kpi` que nunca se usa. Los selectores están en la zona principal.

Si se decide mantener sidebar colapsado, eliminar el CSS del sidebar. Si se decide usar sidebar, mover los filtros ahí y liberar espacio vertical en la zona principal.

**Propuesta**: Eliminar CSS muerto del sidebar. La decisión de layout horizontal para filtros es acertada para dashboards anchos.

### 9.13 Accesibilidad

- Los colores `ok` (#A8D8C4), `warning` (#D9A441), `danger` (#B3261E) sobre fondo oscuro `surface_2` (#1C1A17) tienen buen contraste para texto, pero los badges usan solo color de texto con borde `currentColor` sobre fondo oscuro — algunos combinaciones pueden fallar WCAG AA.
- Los tooltips ⓘ usan `title` attribute que no es accesible por teclado ni lectores de pantalla.
- No hay `aria-label` en los chart containers.

**Propuesta**:

1. Verificar ratios de contraste con WebAIM Contrast Checker. `warning` sobre `bg` (= #D9A441 sobre #0D0C0B) pasa AA para texto grande (3:1+), pero no para texto pequeño.
2. Reemplazar tooltips nativos por un pattern accesible (p.ej. icono con `aria-describedby` y tooltip visible al focus).
3. Añadir `aria-label` a los `st.plotly_chart` containers.

### 9.14 Micro-interacciones y feedback

- No hay spinner ni indicación de carga para las operaciones pesadas (carga de telemetría, carga de SHAP).
- No hay transiciones o animaciones entre estados (cambio de vuelta, cambio de muestra).
- Los selectores no dan feedback inmediato del resultado (no muestran "cargando..." entre reruns).

**Propuesta**:

1. Usar `@st.cache_data(ttl=...)` con spinners habilitados para cargas pesadas, o envolver en `with st.spinner("Cargando telemetría..."):`.
2. Añadir `st.toast()` cuando se selecciona una nueva vuelta desde el top de anomalies: "Cargado Lap 14 de VER".
3. Considerar `st.fragment` (Streamlit >= 1.37) para rerenders parciales sin rerun completo.

---

## 10. Resumen de diseño — prioridades

| Prioridad | Item | Esfuerzo | Impacto |
|-----------|------|----------|---------|
| Alta | 9.1 Cards con panel CSS existente | Bajo | Alto — scan visual inmediato |
| Alta | 9.4 Reemplazar gauge por metric card compacta | Medio | Alto — ahorra 140px verticales |
| Alta | 9.7 Filtros con encabezado, conteo y reset | Bajo | Medio — UX de navegación |
| Alta | 9.5 Reducir ruido en telemetría | Bajo | Medio — legibilidad |
| Media | 9.8 Top vueltas con column_config o cards | Bajo | Medio — consistencia visual |
| Media | 9.2 Cabecera con contexto de datos | Bajo | Medio — orientación |
| Media | 9.3 KPIs con comparación contextual | Medio | Medio — significado |
| Media | 9.10 SHAP global + conexión con telemetría | Medio | Alto — valor analítico |
| Media | 9.9 Panel métricas con mini chart y selector modelo | Medio | Medio — profundidad |
| Media | 9.6 Mapa con dirección, hover enriquecido y caption | Bajo | Medio — contexto |
| Baja | 9.11 Empty states con icono y CTA | Bajo | Bajo — polish |
| Baja | 9.12 Eliminar CSS muerto del sidebar | Muy bajo | Muy bajo — limpieza |
| Baja | 9.13 Accesibilidad (contraste, aria-labels) | Medio | Bajo — cumplimiento |
| Baja | 9.14 Spinners, toasts y fragments | Bajo | Bajo — polish |