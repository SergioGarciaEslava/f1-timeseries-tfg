# Frontend: rendimiento, retirada de prediction error y panel de muestra fijo

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Aligerar la interaccion del dashboard React, eliminar la metrica "prediction error" del UI (preservando `anomaly_score`, `y_true` y `y_hat`, que siguen visibles) y mover el tooltip flotante del circuito (velocidad, throttle, brake, anomaly score, etc.) a un panel fijo anclado en la esquina superior izquierda del mapa.

**Architecture:** Tres frentes desacoplados sobre el frontend React/Vite existente. El rendimiento se ataca por memoizacion + estabilidad de callbacks + reduccion de re-renderizados en CircuitAnomalyMap y TelemetryChart, sin tocar el contrato de datos JSON. La retirada de prediction error es quirurgica: se elimina solo el valor destacado y la mini-grafica de `prediction_error`; `anomaly_score`, `y_true` e `y_hat` permanecen visibles. El campo `prediction_error` se conserva en el JSON exportado por Python para no romper artefactos ya generados, y el frontend pasa a tratarlo como opcional. El panel fijo del circuito es un refactor del bloque `<foreignObject>` actual: pasa a `<div>` posicionado en absoluto sobre el contenedor `.circuit-map`, alimentado por la misma logica `focusPoint`, y sigue mostrando `anomaly_score`.

**Tech Stack:** React 18, TypeScript 5.5, Vite 5, react-plotly.js + plotly.js-dist-min (scattergl), SVG nativo para el mapa.

---

## File Structure

Archivos a tocar (todos existentes; no se crean ficheros nuevos):

- `frontend/src/App.tsx` -- envolver callbacks en `useCallback`, memoizar selecciones derivadas (`selectedTelemetrySample`, `cursorSample`) y estabilizar los fallbacks `?? []` de `shap_local` / `shap_global` con `useMemo`.
- `frontend/src/components/CircuitAnomalyMap.tsx` -- mover tooltip flotante a panel fijo (que sigue mostrando `anomaly_score`), retirar `predictionError` del tipo `Pt` y de la fila "Error", memoizar la malla de circulos invisibles (hit zones) y los segmentos coloreados para que no recalculen en cada hover.
- `frontend/src/components/TelemetryChart.tsx` -- eliminar la mini-grafica de "Prediction Error" (`telemetry-grid__span-6`), envolver `TelemetryMiniChart` en `React.memo`, memoizar `traces`/`shapes`/`layout`/`config` de Plotly y forzar `type: 'scattergl'` donde sea compatible.
- `frontend/src/components/SelectedAnomalyPanel.tsx` -- retirar el label + valor grande de prediction_error; preservar las filas `Real y`, `Predicted y`, `Anomaly score`; renombrar el bloque a `.anomaly-metrics-block`.
- `frontend/src/components/Sidebar.tsx` -- envolver `onSelectLap` callback estable y memoizar `filteredLaps` y `uniqueGPs`.
- `frontend/src/components/DistanceTimelineBar.tsx` -- envolver en `React.memo` para que no se redibuje en hover.
- `frontend/src/components/ExplainabilityPanel.tsx`, `GlobalExplainabilityPanel.tsx`, `ModelMetricsPanel.tsx` -- envolver en `React.memo`.
- `frontend/src/styles/global.css` -- renombrar `.prediction-error-block*` a `.anomaly-metrics-block*` (eliminando solo la regla `> strong` del valor grande); anadir `.circuit-map__panel` (panel fijo top-left) y `.circuit-map-wrap` (envoltorio externo renombrado en App.tsx).
- `frontend/src/data/types.ts` -- marcar `prediction_error` como opcional (no se borra para no romper carga JSON si el backend lo sigue exportando, pero deja de ser obligatorio en tipos).
- `docs/requisitos.md` -- actualizar RFs/RIs afectados.
- `README.md` -- actualizar lista de paneles del dashboard React (seccion "Dashboard React").

---

## Task 1: Retirar solo el valor grande de prediction_error del SelectedAnomalyPanel

**Files:**
- Modify: `frontend/src/components/SelectedAnomalyPanel.tsx:90-106`

> Nota: `anomaly_score`, `y_true` (Real y) e `y_hat` (Predicted y) se mantienen visibles. Lo unico que se retira es la metrica "Prediction error" (label + valor grande). Se renombra el bloque a `.anomaly-metrics-block` porque su contenido deja de ser exclusivamente prediction error.

- [ ] **Step 1: Editar el bloque preservando `Real y`, `Predicted y`, `Anomaly score`**

En `frontend/src/components/SelectedAnomalyPanel.tsx` (lineas ~90-106) hay este bloque:

```tsx
      <div
        className="prediction-error-block"
        style={{ borderColor: severityColor(sample.severity), marginBottom: 'var(--spacing-md)' }}
      >
        <span className="metric-label">Prediction error</span>
        <strong style={{ color: severityColor(sample.severity) }}>
          {formatNumber(sample.prediction_error, 3)}
        </strong>
        <div className="prediction-error-block__rows">
          <span>Real y</span>
          <b className="font-mono">{formatNumber(sample.y_true, 3)}</b>
          <span>Predicted y</span>
          <b className="font-mono">{formatNumber(sample.y_hat, 3)}</b>
          <span>Anomaly score</span>
          <b className="font-mono">{formatNumber(sample.anomaly_score, 3)}</b>
        </div>
      </div>
```

Aplicar tres ediciones:

1. Borrar las dos lineas del label y el valor grande de prediction error:

```tsx
        <span className="metric-label">Prediction error</span>
        <strong style={{ color: severityColor(sample.severity) }}>
          {formatNumber(sample.prediction_error, 3)}
        </strong>
```

2. Renombrar `className="prediction-error-block"` -> `className="anomaly-metrics-block"`.
3. Renombrar `className="prediction-error-block__rows"` -> `className="anomaly-metrics-block__rows"`.

Resultado:

```tsx
      <div
        className="anomaly-metrics-block"
        style={{ borderColor: severityColor(sample.severity), marginBottom: 'var(--spacing-md)' }}
      >
        <div className="anomaly-metrics-block__rows">
          <span>Real y</span>
          <b className="font-mono">{formatNumber(sample.y_true, 3)}</b>
          <span>Predicted y</span>
          <b className="font-mono">{formatNumber(sample.y_hat, 3)}</b>
          <span>Anomaly score</span>
          <b className="font-mono">{formatNumber(sample.anomaly_score, 3)}</b>
        </div>
      </div>
```

El panel pasa de [resumen 3-col -> Prediction error (grande) + 3 rows -> telemetria signals] a [resumen 3-col -> 3 rows -> telemetria signals].

- [ ] **Step 2: `severityColor` se conserva**

`severityColor` sigue usandose en el `borderColor` del bloque renombrado y (si aplica) en el resumen 3-col. No se borra.

Verificar: `grep -n "severityColor" frontend/src/components/SelectedAnomalyPanel.tsx`
Esperable: al menos una referencia (la del `borderColor`).

- [ ] **Step 3: Verificar que el build de TS pasa**

Run: `cd frontend && npm run build`
Expected: build exitoso, sin errores de TS referenciando `prediction_error`, `y_true`, `y_hat` en este archivo.

- [ ] **Step 4: Commit**

```bash
git add frontend/src/components/SelectedAnomalyPanel.tsx
git commit -m "frontend: retirar bloque prediction error del panel de muestra"
```

---

## Task 2: Eliminar la mini-grafica de Prediction Error del TelemetryChart

**Files:**
- Modify: `frontend/src/components/TelemetryChart.tsx:483-497`

- [ ] **Step 1: Borrar el `<div className="telemetry-grid__span-6">` del prediction error**

En `frontend/src/components/TelemetryChart.tsx`, eliminar este bloque (lineas 483-497 aprox):

```tsx
      <div className="telemetry-grid__span-6">
        <TelemetryMiniChart
          title="Prediction Error"
          yCol="prediction_error"
          telemetry={telemetry}
          refTelemetry={refTelemetry}
          cursorSample={cursorSample}
          selectedSample={selectedSample}
          onHoverSample={onHoverSample}
          onSelectSample={onSelectSample}
          isErrorPlot={true}
          threshold={threshold}
          warningThreshold={warningThreshold}
        />
      </div>
```

- [ ] **Step 2: Eliminar el flag `isErrorPlot` del componente interno**

Sigue siendo aceptable dejar el flag muerto a corto plazo; preferimos limpiarlo. Localiza en el mismo archivo:
- prop `isErrorPlot?: boolean` (linea 19) - borrar de la interfaz `TelemetryMiniChartProps`.
- la rama `isErrorPlot ? TELEMETRY_COLORS.error` en el calculo de `colorActual` - simplificar a `isScorePlot ? TELEMETRY_COLORS.score : TELEMETRY_COLORS.actual`.
- los bloques `if (isErrorPlot || isScorePlot)` y `if (isErrorPlot)` que dibujan thresholds en negativo (lineas 184-194 y 221-266) - borrar el bloque `if (isErrorPlot)` completo y dejar el `if (isErrorPlot || isScorePlot)` como `if (isScorePlot)`.
- la entrada `error: 'var(--series-actual)'` del objeto `TELEMETRY_COLORS` - borrar.

- [ ] **Step 3: Verificar tipos**

Run: `cd frontend && npx tsc -b`
Expected: sin errores. Si `tsc` se queja de algun import muerto (por ejemplo `prediction_error` referenciado en otro sitio), pasamos al Task 3 que cubre el resto.

- [ ] **Step 4: Commit**

```bash
git add frontend/src/components/TelemetryChart.tsx
git commit -m "frontend: retirar mini-grafica de prediction error de telemetria"
```

---

## Task 3: Retirar prediction error del tooltip y de los tipos del circuito

**Files:**
- Modify: `frontend/src/components/CircuitAnomalyMap.tsx:32, 179, 333-336`
- Modify: `frontend/src/data/types.ts:89`

- [ ] **Step 1: Borrar `predictionError` del tipo `Pt`**

En `frontend/src/components/CircuitAnomalyMap.tsx`, linea 32: eliminar la propiedad `predictionError: number;` del tipo `Pt`.

- [ ] **Step 2: Borrar el mapeo en `useMemo`**

En el mismo archivo, linea 179: eliminar la linea `predictionError: sample.prediction_error ?? 0,` dentro del `points: Pt[] = valid.map(...)`.

- [ ] **Step 3: Borrar las filas `<span>Error</span><b>{...}</b>` del tooltip**

En el mismo archivo, dentro del JSX del `circuit-tooltip__grid` (lineas 333-336 aprox), eliminar:

```tsx
                <span>Error</span>
                <b>{focusPoint.predictionError.toFixed(3)}</b>
```

(Este sub-paso queda anulado en Task 5 que reescribe el panel completo; lo dejamos aqui por si Task 5 se posterga.)

- [ ] **Step 4: Marcar `prediction_error` como opcional en el tipo**

En `frontend/src/data/types.ts:89`, cambiar:

```ts
  prediction_error: number;
```

por:

```ts
  prediction_error?: number;
```

Razon: el JSON exportado por Python sigue trayendolo (no rompemos el contrato backend), pero el frontend ya no lo usa y no debe asumir su presencia.

- [ ] **Step 5: Build**

Run: `cd frontend && npm run build`
Expected: sin errores, ningun `.tsx` referencia ya `prediction_error` ni `predictionError`.

- [ ] **Step 6: Grep de verificacion**

Run: `grep -rn "prediction_error\|predictionError\|prediction-error" frontend/src/ frontend/index.html 2>/dev/null`
Expected: 0 resultados (excepto el campo opcional en `types.ts`).

- [ ] **Step 7: Commit**

```bash
git add frontend/src/components/CircuitAnomalyMap.tsx frontend/src/data/types.ts
git commit -m "frontend: retirar prediction error de tipos y mapa del circuito"
```

---

## Task 4: Renombrar CSS de prediction-error-block a anomaly-metrics-block

**Files:**
- Modify: `frontend/src/styles/global.css:246-274`

> Nota: los estilos (padding, bordes, grid, fuente) siguen siendo validos para el bloque renombrado, que sigue mostrando Real y / Predicted y / Anomaly score. Solo se borra la regla `.prediction-error-block > strong` (el valor grande de 32px), porque ese strong ya no existe.

- [ ] **Step 1: Renombrar reglas y borrar la del strong grande**

En `frontend/src/styles/global.css`, sustituir el bloque entre las lineas 246 y 274:

```css
/* -- Prediction Error (inline, not card) -- */
.prediction-error-block {
  padding: var(--spacing-md) 0;
  border-top: 1px solid var(--border-medium);
  border-bottom: 1px solid var(--border-medium);
}

.prediction-error-block > strong {
  display: block;
  margin: 6px 0 12px;
  font-size: 32px;
  line-height: 1;
  font-family: var(--font-display);
  font-weight: 600;
}

.prediction-error-block__rows {
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 6px 16px;
  color: var(--text-muted);
  font-size: 12px;
}

.prediction-error-block__rows b {
  color: var(--text);
  font-weight: 500;
  font-family: var(--font-body);
}
```

por:

```css
/* -- Anomaly metrics (inline, not card) -- */
.anomaly-metrics-block {
  padding: var(--spacing-md) 0;
  border-top: 1px solid var(--border-medium);
  border-bottom: 1px solid var(--border-medium);
}

.anomaly-metrics-block__rows {
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 6px 16px;
  color: var(--text-muted);
  font-size: 12px;
}

.anomaly-metrics-block__rows b {
  color: var(--text);
  font-weight: 500;
  font-family: var(--font-body);
}
```

(Se eliminan unicamente las reglas para `.prediction-error-block > strong`, porque ese `<strong>` ya no se renderiza.)

- [ ] **Step 2: Grep de verificacion**

Run: `grep -rn "prediction-error" frontend/src/styles/ frontend/src/`
Expected: 0 resultados (la clase quedo renombrada y los .tsx ya no la usan).

- [ ] **Step 3: Levantar dev server y verificar visualmente**

Run: `cd frontend && npm run dev`
Abrir `http://localhost:5173`, comprobar:
- En el panel "Selected anomaly" ya NO aparece la metrica grande "Prediction error", pero SIGUEN visibles las filas `Real y`, `Predicted y`, `Anomaly score` con el mismo estilo (borde superior/inferior, grid 2 columnas).
- En la cuadricula de telemetria ya no aparece la franja inferior "Prediction Error".
- En el tooltip del circuito ya no aparece la fila "Error".

Cerrar dev server (Ctrl+C) tras la verificacion.

- [ ] **Step 4: Commit**

```bash
git add frontend/src/styles/global.css
git commit -m "frontend: limpiar CSS huerfana de prediction error"
```

---

## Task 5: Panel fijo del circuito en esquina superior izquierda

**Files:**
- Modify: `frontend/src/components/CircuitAnomalyMap.tsx:211-339`
- Modify: `frontend/src/styles/global.css` (anadir `.circuit-map__panel`)

- [ ] **Step 1: Reemplazar el `<foreignObject>` flotante por un panel HTML fuera del SVG**

En `frontend/src/components/CircuitAnomalyMap.tsx`:

Eliminar la logica de posicionado dinamico del tooltip:

```tsx
  const tooltipW = 214;
  const tooltipH = 142;
  let tx = 0;
  let ty = 0;
  if (focusPoint) {
    tx = focusPoint.x + 18;
    ty = focusPoint.y - tooltipH / 2;
    if (tx + tooltipW > CANVAS_W - 8) tx = focusPoint.x - tooltipW - 18;
    if (ty < 8) ty = 8;
    if (ty + tooltipH > CANVAS_H - 8) ty = CANVAS_H - tooltipH - 8;
  }
```

Y el `<foreignObject>` dentro del SVG (lineas ~316-339). En su lugar, justo despues del `</svg>` y antes del `.circuit-map__legend`, anadir el panel fijo:

```tsx
        {focusPoint && (
          <div className="circuit-map__panel" aria-live="polite">
            <div className="circuit-map__panel-top">
              <span>{hoverPoint ? 'Hover sample' : 'Selected sample'}</span>
              <strong>{pointLabel(focusPoint)}</strong>
            </div>
            <div className="circuit-map__panel-score">
              <span>Anomaly score</span>
              <strong>{focusPoint.anomalyScore.toFixed(3)}</strong>
            </div>
            <div className="circuit-map__panel-grid">
              <span>Speed</span>
              <b>{focusPoint.speed?.toFixed(1) ?? '-'} km/h</b>
              <span>Throttle</span>
              <b>{focusPoint.throttle?.toFixed(1) ?? '-'}%</b>
              <span>Brake</span>
              <b>{focusPoint.brake ?? '-'}</b>
              <span>RPM</span>
              <b>{focusPoint.rpm?.toFixed(0) ?? '-'}</b>
            </div>
          </div>
        )}
```

Notas:
- El panel es un `<div>` hermano del `<svg>`, no esta dentro. Ambos hijos del contenedor `.circuit-map` que ya tiene `position: relative`.
- La fila "Error" desaparece. Se anade RPM en su lugar.
- Reutilizamos los nombres BEM `circuit-map__panel*` para no mezclar con `.circuit-tooltip*` (que se pueden borrar o conservar; ver Step 4).

- [ ] **Step 2: Anadir CSS del panel**

En `frontend/src/styles/global.css`, anadir despues de `.circuit-map__legend`:

```css
.circuit-map__panel {
  position: absolute;
  top: 12px;
  left: 12px;
  z-index: 2;
  min-width: 200px;
  max-width: 240px;
  padding: 12px 14px;
  display: flex;
  flex-direction: column;
  gap: 10px;
  background: rgba(17, 19, 26, 0.96);
  border: 1px solid var(--border-medium);
  border-radius: var(--radius-sm);
  box-shadow: 0 10px 24px rgba(0, 0, 0, 0.85);
  color: var(--text);
  font-family: var(--font-body);
  pointer-events: none;
}

.circuit-map__panel-top,
.circuit-map__panel-score,
.circuit-map__panel-grid {
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 4px 12px;
  align-items: baseline;
}

.circuit-map__panel span {
  color: var(--text-dim);
  font-size: 10px;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  font-family: var(--font-display);
}

.circuit-map__panel strong,
.circuit-map__panel b {
  color: var(--text);
  font-family: var(--font-body);
  font-size: 12px;
}

.circuit-map__panel-score strong {
  color: var(--score-high);
  font-size: 18px;
  font-family: var(--font-display);
}
```

Verificar tambien que `.circuit-map__legend` no colisione con el panel. Como el panel va en top-left (`top: 12px; left: 12px`) y la leyenda en top-right (`top: 10px; right: 0`), no se solapan en pantallas >= 900px. En el `@media (max-width: 1180px)` ya existente, ajustar si fuera necesario.

- [ ] **Step 3: Renombrar el envoltorio externo en `App.tsx`**

`App.tsx:83` envuelve el componente con `<div className="circuit-map" style={{ minHeight: '420px' }}>`, y `CircuitAnomalyMap` ya monta internamente otro `<div className="circuit-map">`. Hay dos divs con la misma clase anidados, lo que rompe el anclaje del `.circuit-map__panel` (posicionado absoluto: ancla contra el ancestro relativo mas cercano, y los estilos de ambos `.circuit-map` colisionan).

**Renombrar el envoltorio externo** de `circuit-map` a `circuit-map-wrap`, de modo que `.circuit-map__panel` ancle contra el `.circuit-map` interno del componente (que ya tiene `position: relative`). Dejar:

```tsx
            <div className="circuit-map-wrap" style={{ minHeight: '420px' }}>
              <CircuitAnomalyMap
                telemetry={activeLapDetail.telemetry}
                selectedSample={selectedSample}
                hoverSample={hoverSample}
                onHoverSample={setHoverSample}
                onSelectSample={setSelectedSample}
              />
            </div>
```

Y anadir en `global.css` una regla minima:

```css
.circuit-map-wrap {
  width: 100%;
  display: flex;
  flex-direction: column;
}
```

- [ ] **Step 4: Borrar CSS huerfana de `.circuit-tooltip*`**

Si confirmamos que ningun otro componente usa `circuit-tooltip*`, eliminar el bloque CSS (lineas ~463-504 de `global.css`) para no acumular muerto.

Run: `grep -rn "circuit-tooltip" frontend/src/`
Expected: 0 resultados despues de Task 5/Step 1 (porque eliminamos el `<foreignObject>` con esa clase).

Si la verificacion da 0, eliminar el bloque CSS.

- [ ] **Step 5: Probar visualmente**

Run: `cd frontend && npm run dev`

Verificar:
- Panel fijo en esquina superior izquierda del mapa con: muestra, distancia, anomaly score grande, speed/throttle/brake/RPM.
- El panel no se mueve cuando haces hover en distintos puntos: solo cambian sus valores.
- La leyenda sigue arriba a la derecha del mapa sin solapamiento.
- En viewport estrecho (DevTools, 900px) sigue legible.

- [ ] **Step 6: Commit**

```bash
git add frontend/src/components/CircuitAnomalyMap.tsx frontend/src/App.tsx frontend/src/styles/global.css
git commit -m "frontend: panel fijo del circuito en esquina superior izquierda"
```

---

## Task 6: Estabilizar callbacks y memoizar derivados en App.tsx

> **Prerequisito de Tasks 8 y 9.** Estos tasks dependen de que `onHoverSample`/`onSelectSample`/`onSelectLap` viajen ya envueltos en `useCallback`; sin eso, los `React.memo` de TelemetryMiniChart y CircuitAnomalyMap se invalidan en cada render de App. Ejecutar Task 6 antes que 8 y 9.

**Files:**
- Modify: `frontend/src/App.tsx`

Motivacion (responde a "recargas innecesarias"): cuando `hoverSample` cambia, `App` re-renderiza y pasa nuevos callbacks/objetos a `CircuitAnomalyMap`, `TelemetryChart`, `Sidebar`, etc., aunque las props utiles no hayan cambiado. Memoizar callbacks y derivados evita renders en cascada.

- [ ] **Step 1: Importar `useCallback` y `useMemo`**

En `frontend/src/App.tsx:1`:

```tsx
import { useCallback, useEffect, useMemo, useState } from 'react';
```

- [ ] **Step 2: Envolver setters expuestos como props en `useCallback`**

Dentro del componente `App`, justo antes del `return`, anadir:

```tsx
  const handleSelectLap = useCallback((lapUid: string) => {
    setActiveLapUid(lapUid);
  }, []);

  const handleHoverSample = useCallback((sample: number | null) => {
    setHoverSample(sample);
  }, []);

  const handleSelectSample = useCallback((sample: number | null) => {
    setSelectedSample(sample);
  }, []);
```

Sustituir en el JSX `setActiveLapUid` -> `handleSelectLap`, `setHoverSample` -> `handleHoverSample`, `setSelectedSample` -> `handleSelectSample` en TODAS las ocurrencias del return (CircuitAnomalyMap, TelemetryChart, DistanceTimelineBar, DashboardLayout).

- [ ] **Step 3: Memoizar `cursorSample` y `selectedTelemetrySample`**

Sustituir:

```tsx
  const cursorSample = hoverSample !== null ? hoverSample : selectedSample;
  const selectedTelemetrySample = activeLapDetail?.telemetry.find(t => t.SampleInLap === selectedSample);
```

por:

```tsx
  const cursorSample = useMemo(
    () => (hoverSample !== null ? hoverSample : selectedSample),
    [hoverSample, selectedSample],
  );

  const selectedTelemetrySample = useMemo(
    () => activeLapDetail?.telemetry.find(t => t.SampleInLap === selectedSample),
    [activeLapDetail, selectedSample],
  );
```

- [ ] **Step 4: Estabilizar arrays/objetos pasados con fallback `|| []` a hijos memoizados**

`App.tsx:99` y `App.tsx:100` pasan `activeLapDetail.selected_anomaly?.shap_local || []` y `globalState?.shap_global || []`. El `|| []` crea un array nuevo en cada render, lo que invalida `React.memo` en `ExplainabilityPanel` y `GlobalExplainabilityPanel` (Task 7).

Anadir cerca del top del cuerpo de `App`, junto a las otras `useMemo`:

```tsx
  const EMPTY_LIST = useMemo(() => [], []);

  const shapLocalForPanel = useMemo(
    () => activeLapDetail?.selected_anomaly?.shap_local ?? EMPTY_LIST,
    [activeLapDetail, EMPTY_LIST],
  );

  const shapGlobalForPanel = useMemo(
    () => globalState?.shap_global ?? EMPTY_LIST,
    [globalState, EMPTY_LIST],
  );
```

Sustituir en el JSX:

```tsx
<ExplainabilityPanel shapLocal={shapLocalForPanel} />
<GlobalExplainabilityPanel shapGlobal={shapGlobalForPanel} />
```

Razon: con la fallback estable, la referencia del array no cambia entre hovers cuando los datos subyacentes no cambian, y `React.memo` cumple su funcion.

- [ ] **Step 5: Build**

Run: `cd frontend && npm run build`
Expected: sin errores.

- [ ] **Step 6: Commit**

```bash
git add frontend/src/App.tsx
git commit -m "frontend: estabilizar callbacks y memoizar derivados en App"
```

---

## Task 7: Memoizar componentes hoja con `React.memo`

**Files:**
- Modify: `frontend/src/components/ExplainabilityPanel.tsx`
- Modify: `frontend/src/components/GlobalExplainabilityPanel.tsx`
- Modify: `frontend/src/components/ModelMetricsPanel.tsx`
- Modify: `frontend/src/components/DistanceTimelineBar.tsx`
- Modify: `frontend/src/components/SeverityBadge.tsx`
- Modify: `frontend/src/components/Sidebar.tsx`

Estos componentes reciben props que no cambian con cada hover. Envolverlos en `React.memo` evita renderizarlos cuando solo cambia `hoverSample` o `selectedSample`.

- [ ] **Step 1: Cambiar la exportacion por defecto/nombrada a `React.memo`**

Para cada uno de los archivos arriba, localizar la exportacion del componente. Patron tipico:

```tsx
export const Foo: React.FC<FooProps> = (props) => { ... };
```

Reemplazar por:

```tsx
const FooInner: React.FC<FooProps> = (props) => { ... };
export const Foo = React.memo(FooInner);
```

Importar `React` si no esta ya (`import React from 'react'`).

Componentes a tratar:
- `ExplainabilityPanel`
- `GlobalExplainabilityPanel`
- `ModelMetricsPanel`
- `DistanceTimelineBar`
- `SeverityBadge`
- `Sidebar`

`TelemetryChart` y `CircuitAnomalyMap` se tratan en Task 8 con cuidado extra.

- [ ] **Step 2: Memoizar derivados en Sidebar**

En `frontend/src/components/Sidebar.tsx`, dentro del componente, envolver:

```tsx
  const uniqueGPs = useMemo(
    () => Array.from(new Set(lapsIndex.map(l => l.GP))).sort(),
    [lapsIndex],
  );
  const filteredLaps = useMemo(
    () => lapsIndex.filter(lap => filterGP === '' || lap.GP === filterGP),
    [lapsIndex, filterGP],
  );
```

Anadir `useMemo` al import de React.

- [ ] **Step 3: Build**

Run: `cd frontend && npm run build`
Expected: sin errores. Si hay imports duplicados de `React`, consolidar.

- [ ] **Step 4: Commit**

```bash
git add frontend/src/components/
git commit -m "frontend: memoizar componentes hoja para evitar renders en hover"
```

---

## Task 8: Memoizar trazas, shapes y layout de Plotly en TelemetryChart

**Files:**
- Modify: `frontend/src/components/TelemetryChart.tsx`

Motivacion: cada vez que `cursorSample` cambia (hover), `TelemetryMiniChart` recalcula `traces`, `shapes`, `layout` y `config` y re-renderiza Plotly entero. Solo el cursor (linea vertical) deberia depender del hover; el resto puede memoizarse por `telemetry` + `refTelemetry`.

- [ ] **Step 1: Separar shapes estaticos (severity, thresholds) de shapes dinamicos (cursor)**

Dentro de `TelemetryMiniChart`, reorganizar:

```tsx
  const staticShapes = useMemo(() => {
    const shapes: Partial<Plotly.Shape>[] = [];
    buildSeverityRegions(telemetry, xCol, 'warning').forEach(r => { /* push */ });
    buildSeverityRegions(telemetry, xCol, 'high').forEach(r => { /* push */ });
    if (isScorePlot) { /* push thresholds */ }
    return shapes;
  }, [telemetry, xCol, isScorePlot, threshold, warningThreshold]);

  const cursorShapes = useMemo(() => {
    const shapes: Partial<Plotly.Shape>[] = [];
    if (selectedSample !== null) {
      const s = telemetry.find(t => t.SampleInLap === selectedSample);
      if (s) shapes.push({ /* linea selected */ });
    }
    if (cursorSample !== null && cursorSample !== selectedSample) {
      const s = telemetry.find(t => t.SampleInLap === cursorSample);
      if (s) shapes.push({ /* linea hover */ });
    }
    return shapes;
  }, [telemetry, xCol, selectedSample, cursorSample]);

  const shapes = useMemo(() => [...staticShapes, ...cursorShapes], [staticShapes, cursorShapes]);
```

Importar `useMemo` desde 'react'.

- [ ] **Step 2: Memoizar `traces` y forzar `scattergl`**

Verificar primero el `type` actual de las trazas:

```bash
grep -n "type:" frontend/src/components/TelemetryChart.tsx
```

Si aparecen como `type: 'scatter'` (o sin `type`, que defaultea a SVG `scatter`), cambiarlas a `type: 'scattergl'`. `scattergl` usa WebGL y sostiene 60 fps con miles de puntos; `scatter` renderiza SVG y se degrada rapido.

```tsx
  const traces = useMemo<Partial<Plotly.PlotData>[]>(() => {
    const list: Partial<Plotly.PlotData>[] = [
      { type: 'scattergl', mode: 'lines', /* x, y, line con colorActual */ },
    ];
    if (refCol && refTelemetry && refTelemetry.length > 0) {
      list.unshift({ type: 'scattergl', mode: 'lines', /* trace ref */ });
    }
    if (predictedCol) {
      const py = telemetry.map(t => t[predictedCol]) as number[];
      if (py.some(v => v !== null && v !== undefined && Number.isFinite(v as number))) {
        list.push({ type: 'scattergl', mode: 'lines', /* trace predicted */ });
      }
    }
    return list;
  }, [telemetry, refTelemetry, yCol, refCol, predictedCol, xCol, isScorePlot, title, colorActual]);
```

Nota: `scattergl` no soporta todas las opciones de `scatter` (por ejemplo `shape: 'hv'` en `line` puede no estar disponible). Si la traza de `Brake` usaba `shape: 'hv'`, comprobar tras el cambio que sigue dibujandose como step; si no, dejar esa traza concreta en `scatter`.

- [ ] **Step 3: Memoizar `layout` y `config` de Plotly**

```tsx
  const layout = useMemo<Partial<Plotly.Layout>>(() => ({
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    font: { color: 'var(--text-muted)', family: 'JetBrains Mono, monospace', size: 11 },
    margin: { l: 36, r: 10, t: 5, b: 24 },
    showlegend: false,
    hovermode: 'x unified',
    dragmode: 'pan',
    xaxis: {
      showgrid: true,
      gridcolor: TELEMETRY_COLORS.grid,
      zeroline: false,
      title: { text: xCol === 'Distance' ? 'Distance (m)' : 'Sample', font: { size: 12, color: 'var(--text-muted)' } },
      tickfont: { size: 12, color: 'var(--text-muted)' },
    },
    yaxis: {
      showgrid: true,
      gridcolor: TELEMETRY_COLORS.grid,
      zeroline: false,
      range: yRange,
      fixedrange: false,
      tickfont: { size: 12, color: 'var(--text-muted)' },
    },
    shapes,
  }), [xCol, yRange, shapes]);

  const plotConfig = useMemo<Partial<Plotly.Config>>(() => ({ displayModeBar: false }), []);
```

- [ ] **Step 4: Aplicar React.memo al `TelemetryMiniChart`**

Despues de la declaracion del componente, envolverlo:

```tsx
const TelemetryMiniChart = React.memo(TelemetryMiniChartInner);
```

Renombrar la declaracion del componente original a `TelemetryMiniChartInner` (o usar otro patron equivalente). Importar `React`.

- [ ] **Step 5: Asegurar que `onHoverSample`/`onSelectSample` que entran como prop estan ya estabilizadas**

Task 6 ya las envuelve en `useCallback`. Si no se ha completado todavia Task 6, este memo no aprovecha; coordina la ejecucion.

- [ ] **Step 6: Build y verificacion visual**

Run: `cd frontend && npm run build`
Run: `cd frontend && npm run dev` -> verificar que el hover sobre cualquier mini-grafica sigue dibujando el cursor en todas las graficas y que la seleccion funciona.

- [ ] **Step 7: Commit**

```bash
git add frontend/src/components/TelemetryChart.tsx
git commit -m "frontend: memoizar trazas, shapes y layout de Plotly para reducir renders"
```

---

## Task 9: Memoizar segmentos y hitzones del CircuitAnomalyMap

**Files:**
- Modify: `frontend/src/components/CircuitAnomalyMap.tsx`

Motivacion: ahora mismo cada hover invoca el render entero. `data` ya esta memoizado por `useMemo(..., [telemetry])`, bien. Pero los `points.map(...)` que dibujan ~N segmentos coloreados y ~N circulos hitzone se ejecutan en cada hover. Convertirlos en `useMemo` derivado de `data` baja el coste a casi cero.

- [ ] **Step 1: Memoizar el array de elementos JSX de segmentos**

Dentro del componente, despues de obtener `points`, `maxScore`:

```tsx
  const segments = useMemo(() => (
    points.map((point, index) => {
      const band = scoreBand(point, maxScore);
      return (
        <path
          key={`segment-${point.sample}`}
          d={smoothSegmentPath(points, index)}
          fill="none"
          stroke={bandColor(band)}
          strokeWidth={bandWidth(band)}
          strokeLinecap="butt"
          strokeLinejoin="round"
          opacity={bandOpacity(band)}
          style={{ pointerEvents: 'none' }}
        />
      );
    })
  ), [points, maxScore]);
```

- [ ] **Step 2: Memoizar el array de hitzones (circulos invisibles)**

```tsx
  const hitzones = useMemo(() => (
    points.map(point => (
      <circle
        key={`hit-${point.sample}`}
        cx={point.x}
        cy={point.y}
        r={15}
        fill="transparent"
        style={{ cursor: 'pointer' }}
        onMouseEnter={() => onHoverSample(point.sample)}
        onFocus={() => onHoverSample(point.sample)}
        onClick={() => onSelectSample(point.sample)}
      />
    ))
  ), [points, onHoverSample, onSelectSample]);
```

`onHoverSample` y `onSelectSample` deben venir estables desde App (Task 6).

- [ ] **Step 3: Sustituir en el JSX**

Reemplazar las dos invocaciones inline a `points.map(...)` por `{segments}` y `{hitzones}` respectivamente.

- [ ] **Step 4: Envolver el componente con React.memo**

Al final del archivo:

```tsx
const CircuitAnomalyMapInner: React.FC<CircuitAnomalyMapProps> = ({ ... }) => { ... };
export const CircuitAnomalyMap = React.memo(CircuitAnomalyMapInner);
```

Renombrar la declaracion original a `CircuitAnomalyMapInner`.

- [ ] **Step 5: Build y prueba**

Run: `cd frontend && npm run build`
Run: `cd frontend && npm run dev`
Verificar:
- Hover sobre el mapa sigue mostrando el panel fijo con datos.
- Click sigue seleccionando muestra.
- En DevTools React Profiler (opcional), confirmar que CircuitAnomalyMap solo se renderiza al cambiar de vuelta, no al hacer hover.

- [ ] **Step 6: Commit**

```bash
git add frontend/src/components/CircuitAnomalyMap.tsx
git commit -m "frontend: memoizar segmentos y hitzones del mapa del circuito"
```

---

## Task 10: Reescritura completa de `docs/requisitos.md`

**Files:**
- Rewrite: `docs/requisitos.md`

> Nota: este task ya no es una edicion quirurgica. Se reescribe el documento entero, reconceptualizando los requisitos del sistema desde la perspectiva del autor (Claude) tras analizar codigo, README y dominio. Se permite anadir, fusionar o eliminar requisitos respecto al doc actual. Objetivo: que los requisitos sean defendibles, no una transcripcion del codigo.

- [ ] **Step 1: Analisis previo (lectura de contexto)**

Releer rapidamente:
- `README.md` (vision y fases del pipeline)
- `main.py` y `src/config/config.py` (orquestacion + parametros)
- Estructura de `src/data/`, `src/train/`, `src/export/`, `frontend/src/`
- `docs/requisitos.md` actual (como referencia, no como base de copia)

Pasos mentales:
- Identificar lo esencial (constraints metodologicas: 1 Hz, target fijo, split por LapUID, TSFEL obligatorio, vueltas limpias, etc.).
- Detectar implicitos no documentados (manejo de errores, supuestos del dominio, garantias de orden, tolerancia a artefactos faltantes).
- Marcar lo que sobra (parametros tunables, magic numbers, detalles de implementacion).
- Listar lo nuevo (panel fijo del circuito, retirada de prediction_error, perf RNFs).

- [ ] **Step 2: Estructura propuesta**

Mantener taxonomia RF / RNF / RI, pero reorganizar:

1. **Parte 1 - Pipeline ML** (un bloque RF por fase, sin micro-fragmentar)
   - 1.1 Configuracion y orquestacion
   - 1.2 Extraccion de telemetria
   - 1.3 Construccion del dataset (base + final + TSFEL)
   - 1.4 Entrenamiento y validacion
   - 1.5 Deteccion de anomalias
   - 1.6 Explicabilidad
   - 1.7 Inspeccion visual
2. **Parte 2 - Frontend** (contrato de exportacion + componentes)
3. **Parte 3 - RNF transversales** (reproducibilidad, rendimiento ML, rendimiento frontend, restricciones, calidad, arquitectura)
4. **Parte 4 - RI** (contratos de datos: artefactos, columnas, tipos TS)

Renumerar todos los codigos desde 01 dentro de cada categoria. Adios al numerado heredado: este doc es nuevo.

- [ ] **Step 3: Criterios de redaccion por requisito**

Cada requisito debe incluir:
- Codigo (RF-01, RNF-01, RI-01...)
- Nombre conciso (5-8 palabras)
- Descripcion (1-3 frases) que diga *que* requiere el sistema, no *como* lo hace
- Origen (uno o varios ficheros) cuando exista
- Justificacion cuando el "por que" no sea obvio (sobre todo en RNF y constraints metodologicas)

No copiar literalmente el codigo. No documentar cada `if` o numero magico. Documentar decisiones.

- [ ] **Step 4: Redactar el documento**

Escribir `docs/requisitos.md` desde cero siguiendo Steps 2 y 3.

Cubrir explicitamente:
- Estado post-cambios de este plan: SelectedAnomalyPanel sin valor grande de prediction_error pero con `y_true`, `y_hat`, `anomaly_score`; mini-graficas sin chart de prediction_error pero con `anomaly_score`; panel fijo del circuito en top-left con `anomaly_score`.
- Tres RNF nuevos de rendimiento frontend (estabilidad de renders, coste Plotly con scattergl, coste mapa SVG).
- `prediction_error` opcional en tipos TS, presente en JSON pero no consumido.

- [ ] **Step 5: Auto-revision**

Antes de commit:
- ¿Hay requisitos duplicados o solapados?
- ¿Cada requisito tiene origen claro o justificacion defendible?
- ¿La taxonomia RF/RNF/RI es coherente (nada confundido)?
- ¿Codigos secuenciales sin huecos?
- ¿El total esta en un rango razonable (~80-120 requisitos, no inflado)?

- [ ] **Step 6: Trazabilidad externa**

Run: `grep -rn "RF-\|RNF-\|RI-" README.md docs/`
Si algun otro doc referencia codigos viejos, actualizar o anotar como obsoleto. (Si la lista es larga, no es bloqueante: el doc nuevo es la fuente de verdad.)

- [ ] **Step 7: Commit**

```bash
git add docs/requisitos.md
git commit -m "docs: reescribir requisitos.md reconceptualizado desde cero"
```

---

## Task 11: Actualizar README

**Files:**
- Modify: `README.md` (seccion "Dashboard React")

- [ ] **Step 1: Editar la lista de paneles**

En la seccion `## Dashboard React` (README.md:579-591 aprox), sustituir las dos bullets afectadas:

Quitar:

> - panel de anomalia seleccionada con `y_true`, `y_hat`, error firmado, score y umbrales;
> - grafica sincronizada de telemetria usando Recharts (`Speed`, `Throttle`, `Brake`, `RPM`, `prediction_error`, `Distance`).

Anadir:

> - panel de anomalia seleccionada con distancia, sample, severity, `Real y`, `Predicted y`, `Anomaly score` y umbrales (se retira la metrica destacada de `prediction_error`);
> - graficas sincronizadas de telemetria con Plotly (`Speed`, `Throttle`, `Brake`, `RPM`, `anomaly_score`), con la vuelta de referencia superpuesta cuando existe;
> - panel fijo del circuito en la esquina superior izquierda con los valores de la muestra activa (incluido `anomaly_score`).

Nota: la mencion historica a "Recharts" estaba ya obsoleta (el codigo usa Plotly).

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: actualizar README tras cambios de UX en el dashboard React"
```

---

## Self-review

- Cobertura: cada peticion del usuario tiene tasks dedicados.
  - Mejorar rendimiento: Tasks 6, 7, 8, 9.
  - Quitar prediction error preservando anomaly_score / y_true / y_hat: Tasks 1, 2, 3, 4 (+ docs en 10, 11).
  - Mover el panel del circuito a la esquina superior izquierda: Task 5.
  - Documento de requisitos: Task 10 (actualizar el existente, no duplicar, con codigos RNF-33/34/35).
- Sin placeholders: todos los pasos llevan codigo concreto o comandos exactos.
- Coherencia de tipos/nombres: `circuit-map__panel`, `circuit-map-wrap`, `anomaly-metrics-block`, `handleHoverSample`, `handleSelectSample`, `handleSelectLap` se usan igual en todos los tasks.
- Orden recomendado: 1 -> 2 -> 3 -> 4 -> 5 -> **6** -> 7 -> **8** -> **9** -> 10 -> 11. Task 6 es prerequisito de 8 y 9 (callbacks estables habilitan React.memo).
- Riesgos:
  - Task 1/4 mantienen `Real y`, `Predicted y`, `Anomaly score`. Verificar visualmente tras Task 4 Step 3 que el bloque renombrado conserva borde y grid (el unico estilo borrado es el `> strong` del valor grande).
  - Task 5 renombra el envoltorio externo de `App.tsx` a `circuit-map-wrap`. Si quedan estilos en `global.css` que apuntan al `.circuit-map` externo y no al interno del componente, comprobar que no se rompen.
  - Task 6 Step 4: `EMPTY_LIST` se memoiza dentro del componente; alternativamente puede sacarse a constante de modulo (`const EMPTY_LIST: never[] = [];` fuera del componente) para ser aun mas barato y evitar la dependencia en `useMemo`. Equivalente para `shapLocalForPanel`.
  - Task 8 separa shapes estaticos vs dinamicos: si la `useMemo` de `staticShapes` olvida una dependencia, podemos ver bands que no se actualizan al cambiar de vuelta. La lista incluye `telemetry`, `xCol`, `isScorePlot`, `threshold`, `warningThreshold` — cubre el caso.
  - Task 8 Step 2 cambia el tipo de traza a `scattergl`. `shape: 'hv'` (usado por `Brake` en SVG `scatter`) no esta soportado por WebGL; si el step se pierde visualmente, dejar la traza de Brake como `scatter` y mantener el resto en `scattergl`.

