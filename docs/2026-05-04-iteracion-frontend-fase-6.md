# Fase 6 — Ajuste fino de layout, escala y legibilidad (2026-05-04)

## 1. Qué se ha cambiado

- **CircuitAnomalyMap**: padding aumentado a 80, grosores reducidos ligeramente para evitar recortes, tooltip reimplementado con `foreignObject` y desplazamiento automático de borde, leyenda movida a overlay en esquina inferior derecha.
- **TelemetryChart**: altura ajustada a 210px, sin cambios de layout.
- **App.tsx**: reorganizado el right panel (Selected Anomaly → Model Performance → Explainability), eliminados scrolls internos en top row, right panel y bottom telemetry. Ahora el scroll es general de la página.
- **ModelMetricsPanel**: eliminado `height: 100%`, fuente aumentada a 13px, modelo activo más destacado.
- **ExplainabilityPanel**: estado vacío ahora es un bloque compacto sin altura forzada.

## 2. Componentes modificados

- `frontend/src/components/CircuitAnomalyMap.tsx`
- `frontend/src/components/TelemetryChart.tsx`
- `frontend/src/App.tsx`
- `frontend/src/components/ModelMetricsPanel.tsx`
- `frontend/src/components/ExplainabilityPanel.tsx`

## 3. Cómo se ha evitado el recorte del circuito

- Aumenté `PADDING` de 48 a 80 dentro del viewBox fijo 1000×560, dejando margen suficiente para que el stroke más grueso (base 24px) no sobresalga.
- Reduje ligeramente los grosores: base 24, normal 14, warning 16, high 18. El circuito sigue siendo grueso y premium, pero ahora cabe entero.
- Eliminé `overflow: 'visible'` del SVG para que nada se dibuje fuera del contenedor.

## 4. Cómo se ha mejorado tooltip y leyenda

- **Tooltip**: reemplacé el SVG `<text>` por un `<foreignObject>` que renderiza HTML real. Esto permite tipografía clara, flexbox y sombra. Tiene 200×110px, fondo `#12100E`, borde `rgba(250,249,246,0.18)`, 3 filas bien separadas. El valor de *Prediction Error* aparece en rojo `#C2362B`.
- **Smart positioning**: calculo `tx, ty` a partir del punto seleccionado. Si el tooltip quedaría fuera del viewBox por derecha, se desplaza a la izquierda del punto. Si queda fuera por arriba o abajo, se corrige al borde con margen de 10px.
- **Leyenda**: pasó de ser una barra inferior centrada a un overlay absoluto en la esquina inferior derecha del mapa. Es semitransparente (`rgba(18,16,14,0.92)`), con 4 items pequeños: Normal, Warning, Anomaly, Selected. No compite visualmente con el circuito.

## 5. Cómo se ha reorganizado telemetría

- Mantuve el layout de 6 columnas: Speed, Throttle, Brake en la fila 1 (cada uno span 2); RPM y Prediction Error en la fila 2 (span 3 cada uno).
- Altura de cada chart fijada a 210px.
- Eliminé `overflow: 'hidden'` y `overflowY: 'auto'` del panel inferior. Ahora las 5 tarjetas fluyen con el resto de la página. Si no caben en pantalla, el usuario hace scroll general, no scroll interno cortado.

## 6. Cómo se ha reorganizado panel derecho

- **Orden**: Selected Anomaly (arriba) → Model Performance (medio) → Explainability (abajo).
- **Selected Anomaly**: se mantiene como bloque principal con Prediction Error grande, Distance/Severity arriba, Real/Predicted alineados.
- **Model Performance**: ahora es visible de inmediato, sin `height: 100%` que forzara espacio vacío. Tabla más legible (13px), modelo activo destacado con fondo `surface-3` y estrella amarilla.
- **Explainability vacío**: ahora ocupa una sola línea de texto centrada con padding reducido. No estira el panel innecesariamente.
- Eliminé `overflowY: 'auto'` del right panel. Todo fluye con el scroll general de la página.

## 7. Resultado de `npm run build`

```text
> tsc -b && vite build
...
dist/index.html                     0.72 kB │ gzip:     0.40 kB
dist/assets/index-UkCeQIDh.css      2.37 kB │ gzip:     1.00 kB
dist/assets/index-C_Ab2L1_.js   5,053.39 kB │ gzip: 1,534.51 kB
✓ built in 22.65s
```

Build exitoso, sin errores de TypeScript.

---

## Código modificado

### `frontend/src/components/CircuitAnomalyMap.tsx`

```tsx
import React, { useMemo } from 'react';
import { TelemetrySample } from '../data/types';

interface CircuitAnomalyMapProps {
  telemetry: TelemetrySample[];
  selectedSample: number | null;
  hoverSample: number | null;
  onHoverSample: (sample: number | null) => void;
  onSelectSample: (sample: number | null) => void;
}

const SVG_WIDTH = 1000;
const SVG_HEIGHT = 560;
const PADDING = 80;

const CIRCUIT_COLORS = {
  base: '#3A342D',
  normal: '#D8D0C0',
  warning: '#D9A441',
  high: '#C2362B',
  selected: '#FAF9F6',
  hover: '#BDBAB5',
  start: '#A8D8C4',
};

function buildVisualSeverity(telemetry: TelemetrySample[]): ('normal' | 'warning' | 'high')[] {
  const visual = new Array(telemetry.length).fill('normal') as ('normal' | 'warning' | 'high')[];

  for (let i = 0; i < telemetry.length; i++) {
    if (telemetry[i].severity?.toLowerCase() === 'high') {
      for (let j = Math.max(0, i - 2); j <= Math.min(telemetry.length - 1, i + 2); j++) {
        visual[j] = 'high';
      }
    }
  }

  for (let i = 0; i < telemetry.length; i++) {
    if (telemetry[i].severity?.toLowerCase() === 'warning') {
      for (let j = Math.max(0, i - 1); j <= Math.min(telemetry.length - 1, i + 1); j++) {
        if (visual[j] !== 'high') {
          visual[j] = 'warning';
        }
      }
    }
  }

  return visual;
}

type TrackSegment = {
  id: string;
  severity: 'normal' | 'warning' | 'high';
  points: { x: number; y: number; sample: number }[];
};

export const CircuitAnomalyMap: React.FC<CircuitAnomalyMapProps> = ({
  telemetry,
  selectedSample,
  hoverSample,
  onHoverSample,
  onSelectSample,
}) => {
  const { allPoints, basePath, segments, selectedPoint, hoverPoint, startPoint, selectedSeverity } = useMemo(() => {
    const validPoints = telemetry.filter(t => t.X !== null && t.Y !== null);
    if (validPoints.length === 0) {
      return {
        allPoints: [],
        basePath: '',
        segments: [],
        selectedPoint: null,
        hoverPoint: null,
        startPoint: null,
        selectedSeverity: undefined,
      };
    }

    const xs = validPoints.map(t => t.X!);
    const ys = validPoints.map(t => t.Y!);

    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);

    const rangeX = maxX - minX;
    const rangeY = maxY - minY;

    let scale = 1;
    if (rangeX > 0 && rangeY > 0) {
      scale = Math.min((SVG_WIDTH - PADDING * 2) / rangeX, (SVG_HEIGHT - PADDING * 2) / rangeY);
    } else if (rangeX > 0) {
      scale = (SVG_WIDTH - PADDING * 2) / rangeX;
    } else if (rangeY > 0) {
      scale = (SVG_HEIGHT - PADDING * 2) / rangeY;
    }

    const offsetX = (SVG_WIDTH - rangeX * scale) / 2;
    const offsetY = (SVG_HEIGHT - rangeY * scale) / 2;

    const normalize = (x: number, y: number, sample: number) => ({
      x: (x - minX) * scale + offsetX,
      y: SVG_HEIGHT - ((y - minY) * scale + offsetY),
      sample,
    });

    const points = validPoints.map(t => normalize(t.X!, t.Y!, t.SampleInLap));

    const basePath = points.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(2)} ${p.y.toFixed(2)}`).join(' ');

    const visualSeverity = buildVisualSeverity(telemetry);
    const severityBySample: Record<number, 'normal' | 'warning' | 'high'> = {};
    telemetry.forEach((t, i) => {
      severityBySample[t.SampleInLap] = visualSeverity[i];
    });

    const segmentsList: TrackSegment[] = [];
    let currentSegment: TrackSegment | null = null;

    points.forEach((p, i) => {
      const sev = severityBySample[p.sample] || 'normal';
      if (!currentSegment) {
        currentSegment = { id: `seg-${i}`, severity: sev, points: [p] };
      } else if (currentSegment.severity === sev) {
        currentSegment.points.push(p);
      } else {
        currentSegment.points.push(p);
        segmentsList.push(currentSegment);
        currentSegment = { id: `seg-${i}`, severity: sev, points: [p] };
      }
    });

    if (currentSegment) {
      segmentsList.push(currentSegment);
    }

    const findPoint = (sample: number | null) => {
      if (sample === null) return null;
      return points.find(p => p.sample === sample) || null;
    };

    const selPoint = findPoint(selectedSample);
    const hovPoint = findPoint(hoverSample);
    const stPoint = points[0];
    const selSev = selectedSample !== null
      ? telemetry.find(t => t.SampleInLap === selectedSample)?.severity
      : undefined;

    return {
      allPoints: points,
      basePath,
      segments: segmentsList,
      selectedPoint: selPoint,
      hoverPoint: hovPoint,
      startPoint: stPoint,
      selectedSeverity: selSev,
    };
  }, [telemetry, selectedSample, hoverSample]);

  if (allPoints.length === 0) {
    return <div className="panel flex justify-center items-center text-muted" style={{ height: '100%' }}>No coordinate data (X,Y) for map.</div>;
  }

  const getStrokeWidth = (sev: string) => {
    if (sev === 'high') return 18;
    if (sev === 'warning') return 16;
    return 14;
  };

  const selectedTelemetry = selectedSample !== null
    ? telemetry.find(t => t.SampleInLap === selectedSample)
    : undefined;

  // Tooltip positioning with edge avoidance
  const tooltipW = 200;
  const tooltipH = 110;
  let tx = 0;
  let ty = 0;
  if (selectedPoint) {
    tx = selectedPoint.x + 18;
    ty = selectedPoint.y - tooltipH / 2;
    if (tx + tooltipW > SVG_WIDTH - 10) tx = selectedPoint.x - tooltipW - 18;
    if (ty < 10) ty = 10;
    if (ty + tooltipH > SVG_HEIGHT - 10) ty = SVG_HEIGHT - tooltipH - 10;
  }

  return (
    <div style={{ flex: 1, position: 'relative', width: '100%', height: '100%', display: 'flex', flexDirection: 'column' }}>
      <div style={{ flex: 1, overflow: 'hidden', padding: 'var(--spacing-md)' }}>
        <svg
          viewBox={`0 0 ${SVG_WIDTH} ${SVG_HEIGHT}`}
          style={{ width: '100%', height: '100%', display: 'block' }}
          preserveAspectRatio="xMidYMid meet"
          onMouseLeave={() => onHoverSample(null)}
        >
          {/* Base track */}
          <path
            d={basePath}
            fill="none"
            stroke={CIRCUIT_COLORS.base}
            strokeWidth={24}
            strokeLinecap="round"
            strokeLinejoin="round"
          />

          {/* Severity segments */}
          {segments.map(seg => (
            <path
              key={seg.id}
              d={seg.points.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(2)} ${p.y.toFixed(2)}`).join(' ')}
              fill="none"
              stroke={CIRCUIT_COLORS[seg.severity]}
              strokeWidth={getStrokeWidth(seg.severity)}
              strokeLinecap="round"
              strokeLinejoin="round"
              style={{ pointerEvents: 'none' }}
            />
          ))}

          {/* Start/Finish */}
          {startPoint && (
            <circle
              cx={startPoint.x}
              cy={startPoint.y}
              r={6}
              fill={CIRCUIT_COLORS.start}
              stroke="#12100E"
              strokeWidth={2}
            />
          )}

          {/* Selected Point */}
          {selectedPoint && (
            <g>
              {selectedSeverity?.toLowerCase() === 'high' && (
                <circle
                  cx={selectedPoint.x}
                  cy={selectedPoint.y}
                  r={18}
                  fill="rgba(194, 54, 43, 0.25)"
                />
              )}
              <circle
                cx={selectedPoint.x}
                cy={selectedPoint.y}
                r={12}
                fill="#12100E"
                stroke={CIRCUIT_COLORS.selected}
                strokeWidth={4}
              />

              {/* Tooltip using foreignObject for proper HTML rendering */}
              {selectedTelemetry && (
                <foreignObject x={tx} y={ty} width={tooltipW} height={tooltipH}>
                  <div
                    style={{
                      width: '100%',
                      height: '100%',
                      backgroundColor: '#12100E',
                      border: '1px solid rgba(250, 249, 246, 0.18)',
                      borderRadius: '6px',
                      padding: '12px 14px',
                      display: 'flex',
                      flexDirection: 'column',
                      justifyContent: 'space-between',
                      boxShadow: '0 4px 16px rgba(0,0,0,0.5)',
                      fontFamily: 'Inter, system-ui, sans-serif',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline' }}>
                      <span style={{ fontSize: '11px', color: '#BDBAB5', textTransform: 'uppercase', letterSpacing: '0.06em' }}>Prediction Error</span>
                      <span style={{ fontSize: '15px', fontWeight: 600, color: '#C2362B', fontFamily: 'ui-monospace, monospace' }}>
                        {selectedTelemetry.prediction_error?.toFixed(3) ?? '-'}
                      </span>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline' }}>
                      <span style={{ fontSize: '11px', color: '#BDBAB5', textTransform: 'uppercase', letterSpacing: '0.06em' }}>Distance</span>
                      <span style={{ fontSize: '14px', fontWeight: 500, color: '#FAF9F6', fontFamily: 'ui-monospace, monospace' }}>
                        {selectedTelemetry.Distance?.toFixed(1) ?? '-'} m
                      </span>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline' }}>
                      <span style={{ fontSize: '11px', color: '#BDBAB5', textTransform: 'uppercase', letterSpacing: '0.06em' }}>Severity</span>
                      <span
                        style={{
                          fontSize: '13px',
                          fontWeight: 500,
                          color: selectedSeverity?.toLowerCase() === 'high' ? '#C2362B' : selectedSeverity?.toLowerCase() === 'warning' ? '#D9A441' : '#D8D0C0',
                        }}
                      >
                        {selectedSeverity ?? 'Normal'}
                      </span>
                    </div>
                  </div>
                </foreignObject>
              )}
            </g>
          )}

          {/* Hover Cursor */}
          {hoverPoint && hoverPoint !== selectedPoint && (
            <circle
              cx={hoverPoint.x}
              cy={hoverPoint.y}
              r={5}
              fill={CIRCUIT_COLORS.hover}
            />
          )}

          {/* Interaction targets: invisible circles over each point */}
          {allPoints.map(p => (
            <circle
              key={p.sample}
              cx={p.x}
              cy={p.y}
              r={14}
              fill="transparent"
              style={{ cursor: 'pointer' }}
              onMouseEnter={() => onHoverSample(p.sample)}
              onClick={() => onSelectSample(p.sample)}
            />
          ))}
        </svg>
      </div>

      {/* Legend overlay */}
      <div
        style={{
          position: 'absolute',
          bottom: '20px',
          right: '20px',
          backgroundColor: 'rgba(18, 16, 14, 0.92)',
          border: '1px solid rgba(250, 249, 246, 0.12)',
          borderRadius: '6px',
          padding: '10px 14px',
          display: 'flex',
          flexDirection: 'column',
          gap: '6px',
          backdropFilter: 'blur(4px)',
        }}
      >
        <div style={{ fontSize: '10px', textTransform: 'uppercase', letterSpacing: '0.08em', color: '#8F8A82', marginBottom: '2px' }}>Legend</div>
        <div className="flex items-center gap-sm" style={{ fontSize: '12px', color: '#BDBAB5' }}>
          <div style={{ width: '16px', height: '5px', borderRadius: '2px', backgroundColor: CIRCUIT_COLORS.normal }} /> Normal
        </div>
        <div className="flex items-center gap-sm" style={{ fontSize: '12px', color: '#BDBAB5' }}>
          <div style={{ width: '16px', height: '5px', borderRadius: '2px', backgroundColor: CIRCUIT_COLORS.warning }} /> Warning
        </div>
        <div className="flex items-center gap-sm" style={{ fontSize: '12px', color: '#BDBAB5' }}>
          <div style={{ width: '16px', height: '5px', borderRadius: '2px', backgroundColor: CIRCUIT_COLORS.high }} /> Anomaly
        </div>
        <div className="flex items-center gap-sm" style={{ fontSize: '12px', color: '#BDBAB5' }}>
          <div style={{ width: '8px', height: '8px', borderRadius: '50%', border: '2px solid #FAF9F6' }} /> Selected
        </div>
      </div>
    </div>
  );
};
```

### `frontend/src/components/TelemetryChart.tsx`

```tsx
import React from 'react';
import Plot from 'react-plotly.js';
import { LapDetail, GlobalState, TelemetrySample } from '../data/types';

interface TelemetryMiniChartProps {
  title: string;
  telemetry: TelemetrySample[];
  refTelemetry: TelemetrySample[];
  yCol: keyof TelemetrySample;
  refCol?: keyof TelemetrySample;
  cursorSample: number | null;
  onHoverSample: (sample: number | null) => void;
  onSelectSample: (sample: number | null) => void;
  isErrorPlot?: boolean;
  threshold?: number;
}

const TELEMETRY_COLORS = {
  actual: '#FAF9F6',
  actualMuted: '#D8D0C0',
  reference: '#8F8A82',
  error: '#C2362B',
  anomalyFill: 'rgba(194, 54, 43, 0.18)',
  grid: 'rgba(250, 249, 246, 0.08)',
  threshold: '#D9A441',
  text: '#BDBAB5',
};

const TelemetryMiniChart: React.FC<TelemetryMiniChartProps> = ({
  title, telemetry, refTelemetry, yCol, refCol, cursorSample, onHoverSample, onSelectSample, isErrorPlot, threshold
}) => {
  const COLOR_ACTUAL = isErrorPlot ? TELEMETRY_COLORS.error : TELEMETRY_COLORS.actual;

  const hasDistance = telemetry.some(t => t.Distance !== null && t.Distance !== undefined);
  const xCol = hasDistance ? 'Distance' : 'SampleInLap';

  const x = telemetry.map(t => t[xCol]);
  const y = telemetry.map(t => t[yCol]) as number[];
  const refX = refTelemetry?.map(t => t[xCol]);

  const traces: Partial<Plotly.PlotData>[] = [
    {
      x: x as number[],
      y: y,
      name: title,
      type: 'scattergl',
      mode: 'lines',
      line: { color: COLOR_ACTUAL, width: isErrorPlot ? 2.8 : 2.6 },
      hoverinfo: 'none'
    }
  ];

  if (refCol && refTelemetry && refTelemetry.length > 0) {
    traces.push({
      x: refX as number[],
      y: refTelemetry.map(t => t[refCol]) as number[],
      name: `Ref ${title}`,
      type: 'scattergl',
      mode: 'lines',
      line: { color: TELEMETRY_COLORS.reference, width: 1.8, dash: 'dash' },
      hoverinfo: 'none'
    });
  }

  const shapes: Partial<Plotly.Shape>[] = [];

  // Anomaly Regions
  let inAnomaly = false;
  let startX: number | null = null;
  telemetry.forEach((t) => {
    const isHigh = t.severity === 'high';
    if (isHigh && !inAnomaly) {
      inAnomaly = true;
      startX = Number(t[xCol]);
    } else if (!isHigh && inAnomaly && startX !== null) {
      shapes.push({
        type: 'rect',
        x0: startX,
        x1: Number(t[xCol]),
        y0: 0,
        y1: 1,
        yref: 'paper',
        fillcolor: TELEMETRY_COLORS.anomalyFill,
        opacity: 0.12,
        line: { width: 0 }
      });
      inAnomaly = false;
    }
  });
  if (inAnomaly && startX !== null) {
      shapes.push({
        type: 'rect',
        x0: startX,
        x1: Number(telemetry[telemetry.length - 1][xCol]),
        y0: 0,
        y1: 1,
        yref: 'paper',
        fillcolor: TELEMETRY_COLORS.anomalyFill,
        opacity: 0.12,
        line: { width: 0 }
      });
  }

  // Error plot specific thresholds
  if (isErrorPlot && threshold) {
    shapes.push(
      { type: 'line', x0: 0, x1: 1, xref: 'paper', y0: 0, y1: 0, line: { color: TELEMETRY_COLORS.text, width: 1 } },
      { type: 'line', x0: 0, x1: 1, xref: 'paper', y0: threshold, y1: threshold, line: { color: TELEMETRY_COLORS.threshold, width: 1.5, dash: 'dot' } },
      { type: 'line', x0: 0, x1: 1, xref: 'paper', y0: -threshold, y1: -threshold, line: { color: TELEMETRY_COLORS.threshold, width: 1.5, dash: 'dot' } }
    );
  }

  // Cursor Line
  if (cursorSample !== null) {
    const s = telemetry.find(t => t.SampleInLap === cursorSample);
    if (s) {
      shapes.push({
        type: 'line',
        x0: s[xCol],
        x1: s[xCol],
        y0: 0,
        y1: 1,
        yref: 'paper',
        line: { color: TELEMETRY_COLORS.text, width: 1.5, dash: 'dot' }
      });
    }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', border: '1px solid var(--border)', borderRadius: 'var(--radius-md)', padding: '12px', backgroundColor: 'var(--surface-2)' }}>
      <div style={{ fontSize: '14px', fontWeight: 500, color: TELEMETRY_COLORS.text, marginBottom: '8px' }}>{title}</div>
      <Plot
        data={traces}
        layout={{
          paper_bgcolor: 'rgba(0,0,0,0)',
          plot_bgcolor: 'rgba(0,0,0,0)',
          font: { color: TELEMETRY_COLORS.text, family: 'Inter, system-ui, sans-serif', size: 12 },
          margin: { l: 36, r: 10, t: 5, b: 24 },
          showlegend: false,
          hovermode: 'x unified',
          dragmode: 'pan',
          xaxis: { showgrid: true, gridcolor: TELEMETRY_COLORS.grid, zeroline: false },
          yaxis: { showgrid: true, gridcolor: TELEMETRY_COLORS.grid, zeroline: false },
          shapes
        }}
        useResizeHandler={true}
        style={{ width: '100%', height: '210px' }}
        config={{ displayModeBar: false }}
        onHover={(e) => {
          if (e.points && e.points.length > 0) {
            const pt = e.points[0];
            if (pt.pointIndex !== undefined) {
              const sample = telemetry[pt.pointIndex]?.SampleInLap;
              if (sample !== undefined) onHoverSample(sample);
            }
          }
        }}
        onClick={(e) => {
          if (e.points && e.points.length > 0) {
            const pt = e.points[0];
            if (pt.pointIndex !== undefined) {
              const sample = telemetry[pt.pointIndex]?.SampleInLap;
              if (sample !== undefined) onSelectSample(sample);
            }
          }
        }}
      />
    </div>
  );
};

interface TelemetryChartProps {
  lapDetail: LapDetail;
  globalState: GlobalState;
  cursorSample: number | null;
  onHoverSample: (sample: number | null) => void;
  onSelectSample: (sample: number | null) => void;
}

export const TelemetryChart: React.FC<TelemetryChartProps> = ({ lapDetail, globalState, cursorSample, onHoverSample, onSelectSample }) => {
  const telemetry = lapDetail.telemetry;
  const refTelemetry = lapDetail.reference_telemetry;

  if (!telemetry || telemetry.length === 0) {
    return <div className="panel flex justify-center items-center text-muted">No telemetry data.</div>;
  }

  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(6, minmax(0, 1fr))', gap: 'var(--spacing-md)', padding: 'var(--spacing-md) 0' }}>
      <div style={{ gridColumn: 'span 2' }}>
        <TelemetryMiniChart
          title="Speed (km/h)" yCol="Speed" refCol="Speed" telemetry={telemetry} refTelemetry={refTelemetry}
          cursorSample={cursorSample} onHoverSample={onHoverSample} onSelectSample={onSelectSample}
        />
      </div>
      <div style={{ gridColumn: 'span 2' }}>
        <TelemetryMiniChart
          title="Throttle (%)" yCol="Throttle" refCol="Throttle" telemetry={telemetry} refTelemetry={refTelemetry}
          cursorSample={cursorSample} onHoverSample={onHoverSample} onSelectSample={onSelectSample}
        />
      </div>
      <div style={{ gridColumn: 'span 2' }}>
        <TelemetryMiniChart
          title="Brake (%)" yCol="Brake" refCol="Brake" telemetry={telemetry} refTelemetry={refTelemetry}
          cursorSample={cursorSample} onHoverSample={onHoverSample} onSelectSample={onSelectSample}
        />
      </div>
      <div style={{ gridColumn: 'span 3' }}>
        <TelemetryMiniChart
          title="RPM" yCol="RPM" refCol="RPM" telemetry={telemetry} refTelemetry={refTelemetry}
          cursorSample={cursorSample} onHoverSample={onHoverSample} onSelectSample={onSelectSample}
        />
      </div>
      <div style={{ gridColumn: 'span 3' }}>
        <TelemetryMiniChart
          title="Prediction Error" yCol="prediction_error" telemetry={telemetry} refTelemetry={refTelemetry}
          cursorSample={cursorSample} onHoverSample={onHoverSample} onSelectSample={onSelectSample}
          isErrorPlot={true} threshold={globalState.thresholds.threshold}
        />
      </div>
    </div>
  );
};
```

### `frontend/src/App.tsx`

```tsx
import { useEffect, useState } from 'react';
import { fetchGlobalState, fetchLapsIndex, fetchLapDetail } from './data/dashboardData';
import { GlobalState, LapIndex, LapDetail, TelemetrySample } from './data/types';
import { DashboardLayout } from './components/DashboardLayout';
import { CircuitAnomalyMap } from './components/CircuitAnomalyMap';
import { TelemetryChart } from './components/TelemetryChart';
import { ExplainabilityPanel } from './components/ExplainabilityPanel';
import { ModelMetricsPanel } from './components/ModelMetricsPanel';
import { SeverityBadge } from './components/SeverityBadge';
import { formatNumber } from './utils/formatters';

const DistanceTimelineBar: React.FC<{
  telemetry: TelemetrySample[];
  selectedSample: number | null;
}> = ({ telemetry, selectedSample }) => {
  if (!telemetry || telemetry.length === 0) return null;

  const distances = telemetry.map(t => t.Distance).filter((d): d is number => d !== null && d !== undefined);
  if (distances.length === 0) return null;

  const minD = Math.min(...distances);
  const maxD = Math.max(...distances);
  const range = maxD - minD || 1;

  const getLeft = (d: number) => `${((d - minD) / range) * 100}%`;
  const selectedPoint = telemetry.find(t => t.SampleInLap === selectedSample);
  const selectedDist = selectedPoint?.Distance;

  const regions: { left: string; width: string; color: string; key: number }[] = [];
  let currentRegion: { start: number; end: number; severity: 'high' | 'warning' } | null = null;

  for (let i = 0; i < telemetry.length; i++) {
    const t = telemetry[i];
    const sev = t.severity;
    const dist = t.Distance;
    if ((sev === 'high' || sev === 'warning') && dist !== null && dist !== undefined) {
      if (!currentRegion || currentRegion.severity !== sev) {
        if (currentRegion) {
          regions.push({
            left: getLeft(currentRegion.start),
            width: `${((currentRegion.end - currentRegion.start) / range) * 100}%`,
            color: currentRegion.severity === 'high' ? 'rgba(194, 54, 43, 0.35)' : 'rgba(217, 164, 65, 0.35)',
            key: currentRegion.start,
          });
        }
        currentRegion = { start: dist, end: dist, severity: sev };
      } else {
        currentRegion.end = dist;
      }
    } else {
      if (currentRegion) {
        regions.push({
          left: getLeft(currentRegion.start),
          width: `${((currentRegion.end - currentRegion.start) / range) * 100}%`,
          color: currentRegion.severity === 'high' ? 'rgba(194, 54, 43, 0.35)' : 'rgba(217, 164, 65, 0.35)',
          key: currentRegion.start,
        });
        currentRegion = null;
      }
    }
  }
  if (currentRegion) {
    regions.push({
      left: getLeft(currentRegion.start),
      width: `${((currentRegion.end - currentRegion.start) / range) * 100}%`,
      color: currentRegion.severity === 'high' ? 'rgba(194, 54, 43, 0.35)' : 'rgba(217, 164, 65, 0.35)',
      key: currentRegion.start,
    });
  }

  const ticks: number[] = [];
  const tickStep = 1000;
  const startTick = Math.ceil(minD / tickStep) * tickStep;
  for (let d = startTick; d <= maxD; d += tickStep) {
    ticks.push(d);
  }

  return (
    <div style={{ marginTop: 'var(--spacing-md)', padding: '0 var(--spacing-md) var(--spacing-md) var(--spacing-md)' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
        <span style={{ fontSize: '12px', color: 'var(--text-dim)', textTransform: 'uppercase', letterSpacing: '0.08em' }}>Anomaly Region</span>
        <span className="font-mono text-text" style={{ fontSize: '12px' }}>{maxD.toFixed(0)}m</span>
      </div>
      <div style={{ position: 'relative', height: '32px', backgroundColor: 'var(--surface-2)', borderRadius: 'var(--radius-sm)', overflow: 'hidden' }}>
        {regions.map(r => (
          <div key={r.key} style={{ position: 'absolute', left: r.left, width: r.width, top: 0, bottom: 0, backgroundColor: r.color }} />
        ))}
        {selectedDist !== undefined && (
          <div style={{
            position: 'absolute',
            left: getLeft(selectedDist),
            top: 0,
            bottom: 0,
            width: '2px',
            backgroundColor: '#FAF9F6',
            transform: 'translateX(-1px)'
          }} />
        )}
        {ticks.map(tick => (
          <div key={tick} style={{ position: 'absolute', left: getLeft(tick), top: 0, bottom: 0, width: '1px', backgroundColor: 'rgba(250,249,246,0.1)' }} />
        ))}
      </div>
      <div style={{ position: 'relative', height: '16px', marginTop: '4px' }}>
        {ticks.map(tick => (
          <div key={tick} style={{ position: 'absolute', left: getLeft(tick), transform: 'translateX(-50%)', fontSize: '11px', color: 'var(--text-dim)' }}>
            {tick}m
          </div>
        ))}
      </div>
    </div>
  );
};

function App() {
  const [globalState, setGlobalState] = useState<GlobalState | null>(null);
  const [lapsIndex, setLapsIndex] = useState<LapIndex[]>([]);
  const [activeLapUid, setActiveLapUid] = useState<string | null>(null);
  const [activeLapDetail, setActiveLapDetail] = useState<LapDetail | null>(null);
  const [selectedSample, setSelectedSample] = useState<number | null>(null);
  const [hoverSample, setHoverSample] = useState<number | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    async function loadInitialData() {
      try {
        const [gs, li] = await Promise.all([fetchGlobalState(), fetchLapsIndex()]);
        setGlobalState(gs);
        setLapsIndex(li);
        if (li.length > 0) {
          setActiveLapUid(li[0].LapUID);
        }
      } catch (err: any) {
        setError(err.message || 'Failed to load initial data');
      } finally {
        setLoading(false);
      }
    }
    loadInitialData();
  }, []);

  useEffect(() => {
    if (activeLapUid) {
      setHoverSample(null);
      fetchLapDetail(activeLapUid)
        .then(detail => {
          setActiveLapDetail(detail);
          setSelectedSample(detail.selected_anomaly?.SampleInLap ?? null);
        })
        .catch(err => {
          console.error(err);
          setActiveLapDetail(null);
        });
    }
  }, [activeLapUid]);

  if (loading) return <div style={{ padding: '2rem', color: 'var(--text)' }}>Loading dashboard data...</div>;
  if (error) return <div style={{ padding: '2rem', color: 'var(--danger)' }}>Error: {error}</div>;

  const cursorSample = hoverSample !== null ? hoverSample : selectedSample;
  const selectedTelemetrySample = activeLapDetail?.telemetry.find(t => t.SampleInLap === selectedSample);

  return (
    <DashboardLayout
      globalState={globalState}
      lapsIndex={lapsIndex}
      activeLapUid={activeLapUid}
      onSelectLap={setActiveLapUid}
    >
      {!activeLapDetail ? (
        <div className="flex items-center justify-center text-muted" style={{ height: '400px' }}>
          Loading lap details...
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--spacing-md)' }}>
          
          {/* Top section: Map (Left/Center) + Narrative (Right) */}
          <div style={{ display: 'flex', gap: 'var(--spacing-md)', minHeight: '520px' }}>
            
            {/* Main Map Area */}
            <div className="panel" style={{ flex: '1.7', padding: 0, overflow: 'hidden', display: 'flex', flexDirection: 'column' }}>
              <div style={{ padding: 'var(--spacing-md) var(--spacing-md) 0 var(--spacing-md)' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <div style={{ fontSize: '13px', fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.05em', color: 'var(--text-dim)' }}>
                    Circuit Map
                  </div>
                  <div style={{ fontSize: '14px', color: 'var(--text-muted)' }}>
                    {activeLapDetail.metadata.Driver} • Lap {activeLapDetail.metadata.LapNumber}
                  </div>
                </div>
              </div>
              <div style={{ flex: 1, display: 'flex', flexDirection: 'column' }}>
                <CircuitAnomalyMap 
                  telemetry={activeLapDetail.telemetry}
                  selectedSample={selectedSample}
                  hoverSample={hoverSample}
                  onHoverSample={setHoverSample}
                  onSelectSample={setSelectedSample}
                />
              </div>
            </div>

            {/* Narrative Right Panel */}
            <div style={{ flex: '1', display: 'flex', flexDirection: 'column', gap: 'var(--spacing-md)' }}>
              
              {/* Selected Anomaly Box */}
              <div className="panel" style={{ padding: 'var(--spacing-md)' }}>
                <div style={{ fontSize: '14px', fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.05em', color: 'var(--text-muted)', marginBottom: '16px' }}>
                  Selected Anomaly
                </div>
                {(() => {
                  if (!selectedTelemetrySample) return <div className="text-muted text-sm" style={{ padding: '24px 0', textAlign: 'center' }}>Select a sample on the track or telemetry<br/>to inspect it.</div>;

                  return (
                    <div className="flex flex-col gap-md">
                      <div className="flex justify-between items-center" style={{ paddingBottom: '12px', borderBottom: '1px solid var(--border)' }}>
                        <div className="flex flex-col">
                          <span className="text-dim uppercase tracking-wider" style={{ fontSize: '12px' }}>Distance</span>
                          <span className="font-mono text-text" style={{ fontSize: '16px' }}>{formatNumber(selectedTelemetrySample.Distance, 1)}m</span>
                        </div>
                        <div className="flex flex-col items-end">
                          <span className="text-dim uppercase tracking-wider" style={{ fontSize: '12px', marginBottom: '4px' }}>Severity</span>
                          <span>{selectedTelemetrySample.severity ? <SeverityBadge severity={selectedTelemetrySample.severity} /> : '-'}</span>
                        </div>
                      </div>
                      
                      <div style={{ padding: '20px', backgroundColor: 'var(--bg)', borderRadius: 'var(--radius-md)', border: '1px solid var(--border)' }}>
                        <div className="flex flex-col mb-4">
                          <span className="text-dim uppercase tracking-wider" style={{ fontSize: '12px', marginBottom: '8px' }}>Prediction Error</span>
                          <span className="font-medium text-danger" style={{ fontSize: '42px', lineHeight: 1 }}>{formatNumber(selectedTelemetrySample.prediction_error)}</span>
                        </div>
                        
                        <div className="flex justify-between items-baseline" style={{ marginBottom: '8px' }}>
                          <span className="text-muted" style={{ fontSize: '14px' }}>Real (y_true)</span>
                          <span className="font-mono text-text" style={{ fontSize: '15px' }}>{formatNumber(selectedTelemetrySample.y_true)}</span>
                        </div>
                        <div className="flex justify-between items-baseline">
                          <span className="text-muted" style={{ fontSize: '14px' }}>Predicted (y_hat)</span>
                          <span className="font-mono text-text" style={{ fontSize: '15px' }}>{formatNumber(selectedTelemetrySample.y_hat)}</span>
                        </div>
                      </div>
                    </div>
                  );
                })()}
              </div>

              {/* Model Performance */}
              <ModelMetricsPanel globalState={globalState!} />

              {/* Explainability */}
              <ExplainabilityPanel shapLocal={activeLapDetail.selected_anomaly?.shap_local || []} />

            </div>
          </div>

          {/* Bottom section: Telemetry */}
          <div className="panel" style={{ padding: 0, display: 'flex', flexDirection: 'column' }}>
            <div style={{ padding: 'var(--spacing-md) var(--spacing-md) 0 var(--spacing-md)' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <div style={{ fontSize: '13px', fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.05em', color: 'var(--text-dim)' }}>
                  Telemetry & Residuals
                </div>
                <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                  Actual <span style={{ color: 'var(--text)' }}>—</span> Reference <span style={{ color: 'var(--text-muted)', borderBottom: '1px dashed' }}>---</span> Anomaly Region <span style={{ color: 'var(--danger-soft)' }}>█</span>
                </div>
              </div>
            </div>
            <div>
              <TelemetryChart 
                lapDetail={activeLapDetail} 
                globalState={globalState!}
                cursorSample={cursorSample}
                onHoverSample={setHoverSample}
                onSelectSample={setSelectedSample}
              />
              <DistanceTimelineBar
                telemetry={activeLapDetail.telemetry}
                selectedSample={selectedSample}
              />
            </div>
          </div>

        </div>
      )}
    </DashboardLayout>
  );
}

export default App;
```

### `frontend/src/components/ModelMetricsPanel.tsx`

```tsx
import React from 'react';
import { GlobalState } from '../data/types';
import { formatNumber } from '../utils/formatters';

interface ModelMetricsPanelProps {
  globalState: GlobalState;
}

export const ModelMetricsPanel: React.FC<ModelMetricsPanelProps> = ({ globalState }) => {
  const metrics = globalState.model_metrics;
  
  if (!metrics || metrics.length === 0) {
    return (
      <div className="panel flex items-center justify-center text-muted" style={{ padding: 'var(--spacing-md)' }}>
        No model metrics available.
      </div>
    );
  }

  return (
    <div className="panel" style={{ padding: 'var(--spacing-md)' }}>
      <div style={{ fontSize: '12px', textTransform: 'uppercase', letterSpacing: '0.08em', color: 'var(--text-dim)', marginBottom: '12px' }}>
        Model Performance
      </div>
      
      <div style={{ overflowX: 'auto' }}>
        <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'right', fontSize: '13px' }}>
          <thead>
            <tr style={{ color: 'var(--text-muted)', borderBottom: '1px solid var(--border)' }}>
              <th style={{ textAlign: 'left', paddingBottom: '8px', fontWeight: 500 }}>Model</th>
              <th style={{ paddingBottom: '8px', fontWeight: 500 }}>RMSE</th>
              <th style={{ paddingBottom: '8px', fontWeight: 500 }}>MAE</th>
              <th style={{ paddingBottom: '8px', fontWeight: 500 }}>R²</th>
            </tr>
          </thead>
          <tbody>
            {metrics.map((m) => {
              const isActive = m.model === globalState.active_model;
              return (
                <tr key={m.model} style={{ borderBottom: '1px solid var(--border)', backgroundColor: isActive ? 'var(--surface-3)' : 'transparent' }}>
                  <td style={{ textAlign: 'left', padding: '8px 4px', color: isActive ? 'var(--text)' : 'var(--text-muted)', fontWeight: isActive ? 500 : 400 }}>
                    {m.model} {isActive && <span style={{ color: 'var(--warning)', marginLeft: '4px' }}>★</span>}
                  </td>
                  <td style={{ padding: '8px 4px', fontFamily: 'ui-monospace, monospace', color: isActive ? 'var(--text)' : 'inherit' }}>{formatNumber(m.RMSE, 3)}</td>
                  <td style={{ padding: '8px 4px', fontFamily: 'ui-monospace, monospace', color: isActive ? 'var(--text)' : 'inherit' }}>{formatNumber(m.MAE, 3)}</td>
                  <td style={{ padding: '8px 4px', fontFamily: 'ui-monospace, monospace', color: m.R2 > 0.9 ? 'var(--ok)' : 'inherit' }}>
                    {formatNumber(m.R2, 3)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
};
```

### `frontend/src/components/ExplainabilityPanel.tsx`

```tsx
import React from 'react';
import { ShapLocal } from '../data/types';
import { formatNumber } from '../utils/formatters';

interface ExplainabilityPanelProps {
  shapLocal: ShapLocal[];
}

export const ExplainabilityPanel: React.FC<ExplainabilityPanelProps> = ({ shapLocal }) => {
  if (!shapLocal || shapLocal.length === 0) {
    return (
      <div className="panel" style={{ padding: '12px var(--spacing-md)', textAlign: 'center' }}>
        <div style={{ fontSize: '11px', textTransform: 'uppercase', letterSpacing: '0.08em', color: 'var(--text-dim)', marginBottom: '4px' }}>Explainability</div>
        <div style={{ fontSize: '13px', color: 'var(--text-muted)' }}>
          SHAP values not generated for this model run.
        </div>
      </div>
    );
  }

  // Max width for bars
  const maxAbsShap = Math.max(...shapLocal.map(s => Math.abs(s.shap_value)));

  return (
    <div className="panel" style={{ padding: 'var(--spacing-md)' }}>
      <div style={{ fontSize: '12px', textTransform: 'uppercase', letterSpacing: '0.08em', color: 'var(--text-dim)', marginBottom: '12px' }}>
        Feature Contributions (SHAP)
      </div>
      
      <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
        {shapLocal.map((s, idx) => {
          const isPositive = s.shap_value >= 0;
          const width = maxAbsShap > 0 ? (Math.abs(s.shap_value) / maxAbsShap) * 100 : 0;
          const color = isPositive ? 'var(--explain)' : 'var(--cyan-muted)';
          
          return (
            <div key={idx} style={{ display: 'flex', alignItems: 'center', fontSize: '12px' }}>
              <div style={{ width: '100px', textAlign: 'right', paddingRight: '12px', color: 'var(--text-muted)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                {s.feature}
              </div>
              <div style={{ flex: 1, display: 'flex', alignItems: 'center' }}>
                {/* Center line */}
                <div style={{ width: '1px', height: '16px', backgroundColor: 'var(--border-strong)', marginRight: isPositive ? '0' : '4px' }}></div>
                
                {isPositive ? (
                  <div style={{ width: `${width}%`, height: '16px', backgroundColor: color, borderRadius: '0 2px 2px 0' }} />
                ) : (
                  <div style={{ flex: 1, display: 'flex', justifyContent: 'flex-end' }}>
                    <div style={{ width: `${width}%`, height: '16px', backgroundColor: color, borderRadius: '2px 0 0 2px' }} />
                  </div>
                )}
                
                {!isPositive && <div style={{ width: '1px', height: '16px', backgroundColor: 'var(--border-strong)', marginLeft: '4px' }}></div>}
                
                <div style={{ paddingLeft: '8px', color: 'var(--text-dim)', fontFamily: 'ui-monospace, monospace', width: '60px' }}>
                  {formatNumber(s.shap_value, 2)}
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
```
