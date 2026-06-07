# Dashboard Polish & Documentation - Spec

## Contexto

La spec base del dashboard (`2026-05-02-dashboard-base.md`) deja una interfaz funcional con datos reales pero sin pulido visual: el CSS es mínimo y la estética todavía es la de Streamlit por defecto.

Esta spec cierra la dirección visual warm dark, deja el dashboard defendible en TFG y actualiza la documentación. No introduce funcionalidad nueva.

Inspiración:

- Warp: dark mode cálido, sobrio, casi monocromático.
- Airtable: jerarquía editorial, separadores finos, sin tarjetas anidadas.
- Fórmula 1: contexto funcional, no estética agresiva. El rojo se reserva para anomalías.

Regla operativa: si una decisión visual compite con los datos, eliminarla.

## Alcance

Incluye:

- sistema de tokens CSS warm dark;
- tipografía;
- layout y proporciones;
- estilos de paneles, badges y métricas;
- estados vacíos pulidos;
- coherencia entre figuras Plotly y CSS;
- responsive básico (sin scroll horizontal);
- README actualizado con todas las fases nuevas;
- capturas para la memoria.

No incluye:

- replay timeline interactivo;
- export de informe;
- multipágina real;
- mapping de curvas reales por nombre de circuito.

## Sistema visual

### Paleta

`src/dashboard/styles.py` expone tokens y los inyecta como variables CSS:

```css
:root {
  --bg: #0D0C0B;
  --surface: #151412;
  --surface-2: #1C1A17;
  --surface-3: #24211D;
  --border: rgba(250, 249, 246, 0.10);
  --border-strong: rgba(250, 249, 246, 0.18);
  --text: #FAF9F6;
  --text-muted: #AFAEAC;
  --text-dim: #868584;
  --danger: #B3261E;
  --warning: #D9A441;
  --ok: #A8D8C4;
  --explain: #8E7AB5;
  --cyan-muted: #7FBBC2;
}
```

Uso:

- `--danger`: severidad `high`, `prediction_error` crítico, marcador seleccionado.
- `--warning`: severidad `warning`.
- `--ok`: estado normal.
- `--explain`: barras SHAP, paneles de explicabilidad.
- `--cyan-muted`: línea ocasional de telemetría (`Speed` o `RPM`), uso escaso.

Prohibido en CSS y en figuras Plotly:

- neón, glow fuerte, gradientes llamativos, cyberpunk;
- rojo como color estructural de fondos o headers;
- azul eléctrico.

### Tipografía

```css
font-family: Inter, Geist, Manrope, system-ui, sans-serif;
font-feature-settings: "tnum" 1;
```

Escala:

- page title: 28-32px, weight 400/500.
- panel title: 13-14px, uppercase, letter-spacing 1.2-1.4px.
- metric number: 28-40px, weight 400/500.
- body: 14-16px, weight 400.
- caption: 12px, `--text-dim`.

Reglas:

- nunca uppercase en párrafos enteros, solo en labels;
- nunca bold pesado;
- métricas siempre con tabular nums.

### Superficies

- fondos planos.
- bordes finos `--border`.
- separadores internos sin sombra ni blur.
- radios pequeños (8px máximo).
- nada de glassmorphism, ruido, orbes.
- nada de cards dentro de cards.

## Layout

Pantalla principal (referencia):

```text
┌────────────────────────────────────────────────────────────┐
│ Header fino                                                │
├──────┬───────────────────────────────────────┬─────────────┤
│ Side │ Circuit map + anomaly focus           │ Right panel │
│ bar  │                                       │             │
├──────┴───────────────────────────────────────┴─────────────┤
│ Telemetry synchronized panel                                │
└─────────────────────────────────────────────────────────────┘
```

Proporciones desktop:

- sidebar: 240-280px (debe permitir navegación rápida y lista de top anómalas);
- header: 56-72px;
- panel central (circuito): mínimo 55% del ancho útil, altura generosa;
- panel derecho (anomalía + SHAP + métricas): 320-400px;
- telemetría inferior: 420-520px de alto (más espacio para lectura temporal).

Implementación: `st.set_page_config(layout="wide")` y CSS para corregir el padding horizontal de Streamlit. La sidebar la provee Streamlit; se reduce ancho con CSS.

Responsive básico:

- desktop: layout completo.
- tablet (<1100px): panel derecho debajo del circuito en una columna.
- mobile (<700px): apilado vertical.
- en todos los anchos: sin scroll horizontal.

No se invierte tiempo en perfeccionar móvil. La defensa se hace en desktop.

## Aplicación a componentes

### `Header`

- altura compacta;
- fondo `--surface`, borde inferior `--border`;
- columnas: nombre `F1 Anomaly Intelligence`, contexto (año / GP / driver / lap), modelo activo, estado de análisis;
- nada de hero, nada de gradientes.

### `Sidebar`

- ancho 240-280px para permitir contenido útil, no solo iconos;
- filtros encadenados compactos (Year/GP en una fila, Driver/Lap en otra) para reducir scroll;
- lista "Top anomalous laps": tabla compacta con las 10 vueltas más anómalas del filtro actual (Driver/GP), ordenadas por `max_anomaly_score`. Clic en una fila salta directamente a esa vuelta y su peor anomalía. Esto acelera la exploración respecto al cascada de 5 selectores;
- KPIs globales fijos arriba del sidebar: total de anomalías, modelo activo, threshold, tasa global. Que el sidebar sea un panel de control, no solo navegación;
- texto en `--text-muted` salvo item activo (`--text`);
- separadores finos entre secciones.

### `CircuitAnomalyMap`

Objetivo: el circuito debe verse como un trazado, no como un garabato fino. Debe ocupar espacio suficiente para apreciar dónde ocurre cada anomalía.

- tamaño: mínimo 580-650px de alto, ancho completo de su columna;
- estático: sin zoom, pan ni scroll del ratón (`fixedrange=True`, `dragmode=False`); el mapa debe entrar completo sin interacción;
- traza base gruesa (ancho 6-10px, color `--text-dim` opaco) para simular la pista;
- **colorear segmentos por `prediction_error`**: la línea del circuito se divide en tramos cortos (cada ~2-5 muestras) y cada tramo toma color según el error en ese punto (verde tenue/error bajo → amarillo → rojo/error alto). Esto comunica el *patrón* espacial del error, no solo puntos aislados;
- encima, markers warning `--warning` y high `--danger` con borde `--bg` para anomalías confirmadas;
- punto seleccionado: marker grande con borde `--text` y halo sutil;
- barra de sectores estimados debajo del mapa: S1, S2, S3 calculados por terciles de `Distance`. Un indicador vertical muestra dónde está la muestra seleccionada. Da contexto espacial inmediato sin necesidad de memorizar el circuito;
- hovertemplate sobrio con `SampleInLap`, `Distance`, `prediction_error`, `anomaly_score`, `severity`;
- si no hay coordenadas `X`/`Y`, el panel muestra estado vacío con instrucción operativa. No se intenta dibujar un circuito genérico ni usar mocks.

### `SelectedAnomalyPanel`

- composición editorial: filas con label en `--text-muted` y valor en `--text` con tabular nums;
- separadores finos entre bloques;
- `SeverityBadge` integrado, no como tarjeta;
- `Prediction error` con color por signo: `--ok` si `|error|` bajo, `--warning` o `--danger` si severidad `warning`/`high`.

### `ModelMetricsPanel`

- bloques `MetricBlock` reutilizables;
- número grande, label `--text-muted` arriba;
- delta opcional con flecha sobria;
- evitar tarjetas cuadradas idénticas pegadas; alternar tamaños para ritmo visual.

### `ExplainabilityPanel`

- barras horizontales finas;
- color por signo de SHAP: positivo `--explain`, negativo `--cyan-muted`;
- `feature_value` en label secundario;
- texto explicativo breve en `--text-muted`.

### `TelemetryPanel`

Objetivo: mostrar el paso del tiempo/distancia de forma clara, resaltar el contexto de la anomalía y permitir comparar con comportamiento normal.

- eje X: `Distance` (distancia recorrida en metros), no `SampleInLap`. El eje debe tener ticks legibles con unidades;
- reducir a **3 subgráficos verticales sincronizados** con más altura cada uno (ya no 5 apilados):
  1. `Speed` + `RPM` (eje Y dual o superpuestos, colores distintos);
  2. `Throttle` + `Brake` (áreas rellenas o líneas, para ver el perfil de conducción);
  3. `prediction_error` con `y_true` y `y_hat` superpuestos (líneas punteadas finas) además del error. Esto hace tangible el fallo del modelo;
- resaltar zonas anómalas: en los 3 paneles, sombrear con `vrect` los intervalos donde `is_anomaly == True` (color `--danger` a ~8-12% opacidad). Así se ve la duración y el contexto de la anomalía, no solo un punto;
- banda de threshold en el panel de error: sombreado `--surface-3` entre `-threshold` y `+threshold`, con líneas punteadas `--warning` en los bordes;
- cursor vertical `--text-dim` en la `Distance` de la muestra seleccionada, visible en los 3 paneles;
- **comparación con vuelta de referencia**: para cada panel, superponer una línea fina punteada (`--text-dim`, 30% opacidad) con la telemetría de una vuelta "normal" del mismo piloto en el mismo GP. La vuelta de referencia se define como la vuelta del mismo piloto con menor `mean_anomaly_score` (o `max_severity == "normal"` si existe). Si no hay vuelta normal disponible, se omite sin romper el layout;
- altura total del panel: 420-520px para evitar compresión. Cada subplot debe ser legible sin esfuerzo.

### `SeverityBadge`

- texto + color, nunca solo color;
- normal `--ok`, warning `--warning`, high `--danger`;
- borde fino, fondo apenas perceptible.

## Estados vacíos pulidos

Mismos mensajes que en spec base, ahora con:

- contenedor `--surface`, borde `--border`;
- texto centrado en `--text-muted`;
- caption con instrucción operativa en `--text-dim`;
- icono opcional discreto.

Ejemplo:

```text
No SHAP artifacts found.
Run the explainability phase to inspect local feature contributions.
```

## Coherencia Plotly ↔ CSS

`charts.py` recibe los tokens de `styles.py` (no los hardcodea). Cada figura usa:

- `paper_bgcolor` y `plot_bgcolor` transparentes;
- `font.color` `--text-muted`;
- líneas de eje `--border`;
- gridlines finas `--border` o desactivadas;
- hover label fondo `--surface-2`, texto `--text`.

Los colores de severidad en figuras se importan del mismo diccionario que el CSS. Si se cambia un token, cambia en todas partes.

## README

Actualizar `README.md` para reflejar todas las fases de las specs 1-5:

- nuevas columnas de `anomaly_scores.parquet`: `prediction_error`, `absolute_error`, `severity`, `threshold`, `visual_warning_threshold`;
- nuevas columnas de `anomaly_by_lap.parquet`: `max_severity`, `top_sample_in_lap`;
- nueva estructura de `thresholds.json` con `warning_quantile` y `score_type`;
- nuevos artefactos `feature_columns.json` y `model_metadata.json`;
- nueva fase de explicabilidad con flag, defaults y artefactos `shap_local.parquet`, `shap_global.parquet`, `shap_summary.json`;
- comando para lanzar dashboard:
  ```bash
  uv run streamlit run app.py
  ```
- aviso explícito: SHAP se calcula solo para top anomalías y una muestra global, no para todo el dataset;
- limitaciones metodológicas (sección o referencia):
  - no existen etiquetas reales de anomalía;
  - severidad es categoría visual derivada;
  - SHAP explica el modelo, no causalidad física;
  - drift es evidencia secundaria.

Si el README crece demasiado, mover las definiciones detalladas a `docs/01_definicion_dataset.md` o a un nuevo `docs/02_anomalias_y_explicabilidad.md` y dejar punteros desde el README.

## Capturas para la memoria

Generar y guardar **localmente** (para incluir en la memoria del TFG; no son artefactos del repo):

- pantalla principal con vuelta más anómala seleccionada;
- detalle de circuito con anomalías high resaltadas;
- panel de telemetría con zona anómala visible;
- panel SHAP local con top features;
- panel de métricas del modelo activo;
- estado vacío de SHAP (forzando la fase a saltarse).

Convención: PNG en `docs/figures/dashboard/` con prefijo `2026-05_dashboard_*.png`. Carpeta añadida a `.gitignore` para no commitear binarios; la convención sí se documenta en README.

Estas capturas **no bloquean** la verificación automatizada ni los criterios de aceptación de código (tests, arranque del dashboard). Su existencia es responsabilidad del autor para la defensa, no condición para considerar la spec implementada.

## Tests

No se añaden tests nuevos.

`tests/test_dashboard_charts.py` (de la spec base) sigue pasando con los nuevos estilos. Si las funciones de chart pasan a recibir un `theme` o tokens, los tests se actualizan para inyectar los mismos valores.

## Verificación manual

```bash
uv run streamlit run app.py
```

Checklist visual (debe cumplirse):

- fondo cálido oscuro, no negro puro;
- ningún elemento con glow ni gradiente fuerte;
- el rojo solo aparece en severidad `high`, zonas anómalas sombreadas y selección crítica;
- tipografía Inter activa (o fallback);
- métricas con tabular nums alineadas;
- bordes finos y consistentes;
- sin scroll horizontal en desktop ni en tablet;
- estados vacíos visibles cuando se borra un artefacto a mano;
- figuras Plotly sin fondo blanco residual;
- circuito estático (no zoom) con trazado grueso y segmentos coloreados por error;
- barra de sectores S1/S2/S3 visible debajo del circuito;
- telemetría con eje X en metros (`Distance`) y zonas anómalas sombreadas en los 3 paneles;
- línea de referencia (vuelta normal) superpuesta en telemetría cuando existe;
- sidebar con lista de top anomalous laps clickeable.

## Criterios de aceptación

- `src/dashboard/styles.py` define los tokens y los inyecta como CSS al arrancar.
- `charts.py` consume los tokens y no hardcodea colores.
- El dashboard se ve cálido, sobrio y editorial; sin neón ni glow.
- El rojo está reservado a severidad alta, zonas anómalas sombreadas y marcador crítico.
- Estados vacíos son legibles, sobrios y accionables.
- Responsive básico: no rompe ni produce scroll horizontal en tablet.
- README documenta todas las fases nuevas (specs 1-3) y el comando del dashboard.
- `docs/figures/dashboard/` está documentada como convención en README y añadida a `.gitignore`. Las capturas en sí son responsabilidad del autor para la memoria y no bloquean la aceptación de código.
- Circuito: estático, grueso (6-10px), segmentos coloreados por `prediction_error`, barra de sectores S1/S2/S3 visible.
- Telemetría: 3 paneles sincronizados con eje X en `Distance`, zonas anómalas sombreadas en todos los paneles, comparación con vuelta de referencia cuando existe.
- Sidebar: incluye lista clickeable de top anomalous laps y KPIs globales.
- `uv run python -m unittest` pasa.
- `uv run streamlit run app.py` arranca sin warnings ni tracebacks.

## Fuera de alcance

- Replay timeline interactivo con animación.
- Export PDF / informe descargable.
- Multipágina real.
- Mapping de curvas reales por nombre de circuito (los sectores son estimados por distancia).
- Animaciones decorativas.
- Optimización exhaustiva de móvil.
