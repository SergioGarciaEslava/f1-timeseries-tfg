# Iteración Frontend - Resumen Técnico (2026-05-03)

## 1. Qué se ha cambiado

- **CircuitAnomalyMap**: reescrita la normalización del SVG a un `viewBox` fijo, línea base visible, grosores aumentados, expansión visual de anomalías, círculos invisibles para hover/click precisos, `selectedPoint` con label flotante y halo de severidad.
- **TelemetryChart**: eliminadas todas las CSS variables de Plotly, colores hex fijos, grid layout de 6 columnas, alturas y grosores ajustados.
- **App.tsx**: añadido el componente `DistanceTimelineBar` debajo de la telemetría.
- **CSS**: añadidas utilidades faltantes (`gap-lg`, `gap-xl`, `items-end`, `items-baseline`) y token `--cyan-muted`.

## 2. Componentes modificados

- `frontend/src/components/CircuitAnomalyMap.tsx`
- `frontend/src/components/TelemetryChart.tsx`
- `frontend/src/App.tsx`
- `frontend/src/styles/global.css`
- `frontend/src/styles/tokens.css`

## 3. Cómo se ha corregido la normalización del SVG

Se han fijado constantes de canvas:

```ts
const SVG_WIDTH = 1000;
const SVG_HEIGHT = 560;
const PADDING = 48;
```

El cálculo ahora es:

1. Extraer `minX, maxX, minY, maxY` de los puntos válidos.
2. Calcular `scale = Math.min((1000 - 96) / rangeX, (560 - 96) / rangeY)`.
3. Centrar con `offsetX = (1000 - rangeX * scale) / 2` e `offsetY` análogo.
4. Invertir el eje Y: `y = 560 - ((yReal - minY) * scale + offsetY)`.
5. El SVG usa `viewBox="0 0 1000 560"`, así que el grosor del `stroke` es consistente independientemente de la pista real.

## 4. Cómo se ha hecho más visible el circuito

- **Línea base**: se dibuja primero un `path` completo con `stroke="#3A342D"` y `strokeWidth={26}`.
- **Segmentos por severidad**: grosores `normal=16`, `warning=18`, `high=20`.
- **Ampliación visual**: la función `buildVisualSeverity` crea una severidad de pintado que expande `high` ±2 muestras y `warning` ±1 muestra, **sin modificar los datos originales**. Esto hace que las anomalías puntuales se vean como tramos.
- **Interacción**: se añadieron círculos invisibles (`r={14}`) sobre cada punto normalizado. El hover y click ahora apuntan al sample real, no al punto medio de un segmento.
- **Selected point**: radio 12, fill `#12100E`, stroke `#FAF9F6` de 4px. Si la severidad es `high`, aparece un halo rojo translúcido (`r={18}`). Junto a él, un grupo SVG (`<g>`) con `<rect>` y `<text>` muestra *Prediction Error*, *Distance* y *Severity*.

## 5. Cómo se han corregido colores de Plotly

Se definió `TELEMETRY_COLORS` con valores hex/rgba directos:

```ts
const TELEMETRY_COLORS = {
  actual: '#FAF9F6',
  reference: '#8F8A82',
  error: '#C2362B',
  anomalyFill: 'rgba(194, 54, 43, 0.18)',
  grid: 'rgba(250, 249, 246, 0.08)',
  threshold: '#D9A441',
  text: '#BDBAB5',
};
```

Todas las trazas, `shapes` (`fillcolor`, `line.color`), ejes (`gridcolor`) y fuentes del `layout` de Plotly usan estas constantes. *Prediction Error* ya no puede caer en azul automático porque no queda ninguna `var(--danger)` dentro de la configuración de Plotly.

## 6. Cómo se ha mejorado la telemetría

- **Composición**: se cambió el grid a `grid-template-columns: repeat(6, minmax(0, 1fr))`.
  - Fila 1: Speed (span 2), Throttle (span 2), Brake (span 2).
  - Fila 2: RPM (span 3), Prediction Error (span 3).
- **Tamaños**: altura de cada chart 230px. Línea real 2.6px (error 2.8px), referencia 1.8px dashed. Títulos 14px, labels 12px mínimo.
- **Legibilidad**: la grid evita la compresión de 5 tarjetas en una fila. El color de referencia es gris dashed y no compite con la línea real.

## 7. Cómo se ha añadido la timeline

Se creó un componente `DistanceTimelineBar` dentro de `App.tsx` que se renderiza debajo de `<TelemetryChart />`.

- Lee `Distance` de cada muestra de `telemetry`.
- Calcula `minD`, `maxD` y posiciona regiones de anomalías (`high`/`warning`) como capas absolutas con colores semitransparentes.
- Dibuja marcas verticales cada 1000m y sus labels debajo.
- Muestra una línea blanca vertical en la distancia del `selectedSample`.
- Muestra la etiqueta "Anomaly Region" a la izquierda y la distancia final (`maxD`) a la derecha.

## 8. Resultado de `npm run build`

```text
> tsc -b && vite build
...
dist/index.html                     0.72 kB │ gzip:     0.40 kB
dist/assets/index-UkCeQIDh.css      2.37 kB │ gzip:     1.00 kB
dist/assets/index-CJ55RnTg.js   5,052.57 kB │ gzip: 1,534.32 kB
✓ built in 23.60s
```

Build exitoso, sin errores de TypeScript ni de Vite.
