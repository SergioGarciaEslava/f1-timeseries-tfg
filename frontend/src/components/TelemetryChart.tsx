import React from 'react';
import Plot from 'react-plotly.js';
import { LapDetail, GlobalState, TelemetrySample } from '../data/types';

interface TelemetryMiniChartProps {
  title: string;
  telemetry: TelemetrySample[];
  refTelemetry: TelemetrySample[];
  yCol: keyof TelemetrySample;
  refCol?: keyof TelemetrySample;
  predictedCol?: keyof TelemetrySample;
  unit?: string;
  yRange?: [number, number];
  chartClassName?: string;
  cursorSample: number | null;
  selectedSample: number | null;
  onHoverSample: (sample: number | null) => void;
  onSelectSample: (sample: number | null) => void;
  isErrorPlot?: boolean;
  isScorePlot?: boolean;
  threshold?: number;
  warningThreshold?: number | null;
}

const TELEMETRY_COLORS = {
  actual: 'var(--series-actual)',
  reference: 'var(--series-reference)',
  predicted: 'var(--series-predicted)',
  error: 'var(--severity-high)',
  score: 'var(--score-high)',
  warningOverlay: 'var(--anomaly-overlay-warning)',
  highOverlay: 'var(--anomaly-overlay-high)',
  thresholdHigh: 'var(--severity-high)',
  thresholdWarning: 'var(--severity-warning)',
  cursorHover: 'rgba(246, 241, 232, 0.58)',
  cursorSelected: 'var(--text)',
  grid: 'rgba(246, 241, 232, 0.075)',
  text: 'var(--text-muted)',
  textDim: 'var(--text-dim)',
};

type SeverityKey = 'high' | 'warning';

function buildSeverityRegions(
  telemetry: TelemetrySample[],
  xCol: 'Distance' | 'SampleInLap',
  severity: SeverityKey,
): Array<{ x0: number; x1: number }> {
  const regions: Array<{ x0: number; x1: number }> = [];
  let inSeg = false;
  let startX: number | null = null;
  let lastX: number | null = null;

  for (let i = 0; i < telemetry.length; i++) {
    const t = telemetry[i];
    const sevRaw = t.severity?.toLowerCase();
    const matches = sevRaw === severity;
    const xv = Number(t[xCol]);
    if (!Number.isFinite(xv)) continue;

    if (matches && !inSeg) {
      inSeg = true;
      startX = xv;
    } else if (!matches && inSeg && startX !== null) {
      regions.push({ x0: startX, x1: xv });
      inSeg = false;
      startX = null;
    }
    lastX = xv;
  }
  if (inSeg && startX !== null && lastX !== null) {
    regions.push({ x0: startX, x1: lastX });
  }
  return regions;
}

const TelemetryMiniChart: React.FC<TelemetryMiniChartProps> = ({
  title,
  telemetry,
  refTelemetry,
  yCol,
  refCol,
  predictedCol,
  unit,
  yRange,
  chartClassName,
  cursorSample,
  selectedSample,
  onHoverSample,
  onSelectSample,
  isErrorPlot,
  isScorePlot,
  threshold,
  warningThreshold,
}) => {
  const colorActual = isScorePlot
    ? TELEMETRY_COLORS.score
    : isErrorPlot
    ? TELEMETRY_COLORS.error
    : TELEMETRY_COLORS.actual;

  const hasDistance = telemetry.some(t => t.Distance !== null && t.Distance !== undefined);
  const xCol: 'Distance' | 'SampleInLap' = hasDistance ? 'Distance' : 'SampleInLap';

  const x = telemetry.map(t => t[xCol]);
  const y = telemetry.map(t => t[yCol]) as number[];
  const customdata = telemetry.map(t => t.SampleInLap);

  const traces: Partial<Plotly.PlotData>[] = [
    {
      x: x as number[],
      y: y,
      name: title,
      type: 'scattergl',
      mode: 'lines',
      customdata,
      line: { color: colorActual, width: isScorePlot ? 3 : isErrorPlot ? 2.4 : 2.6, shape: yCol === 'Brake' ? 'hv' : 'linear' },
      fill: isScorePlot ? 'tozeroy' : undefined,
      fillcolor: isScorePlot ? 'rgba(255, 45, 32, 0.22)' : undefined,
      hoverinfo: 'none',
    } as Partial<Plotly.PlotData>,
  ];

  if (refCol && refTelemetry && refTelemetry.length > 0) {
    traces.unshift({
      x: refTelemetry.map(t => t[xCol]) as number[],
      y: refTelemetry.map(t => t[refCol]) as number[],
      name: `Ref ${title}`,
      type: 'scattergl',
      mode: 'lines',
      customdata: refTelemetry.map(t => t.SampleInLap),
      line: { color: TELEMETRY_COLORS.reference, width: 1.9, dash: 'dash' },
      opacity: 0.95,
      hoverinfo: 'none',
    } as Partial<Plotly.PlotData>);
  }

  if (predictedCol) {
    const py = telemetry.map(t => t[predictedCol]) as number[];
    if (py.some(v => v !== null && v !== undefined && Number.isFinite(v as number))) {
      traces.push({
        x: x as number[],
        y: py,
        name: `Predicted ${title}`,
        type: 'scattergl',
        mode: 'lines',
        customdata,
        line: { color: TELEMETRY_COLORS.predicted, width: 1.7, dash: 'dot' },
        opacity: 0.9,
        hoverinfo: 'none',
      } as Partial<Plotly.PlotData>);
    }
  }

  const shapes: Partial<Plotly.Shape>[] = [];

  // Anomaly regions: warning first (under), high after (over) - subtle background
  buildSeverityRegions(telemetry, xCol, 'warning').forEach(r => {
    shapes.push({
      type: 'rect',
      x0: r.x0,
      x1: r.x1,
      y0: 0,
      y1: 1,
      yref: 'paper',
      fillcolor: TELEMETRY_COLORS.warningOverlay,
      line: { width: 0 },
      layer: 'below',
    });
  });
  buildSeverityRegions(telemetry, xCol, 'high').forEach(r => {
    shapes.push({
      type: 'rect',
      x0: r.x0,
      x1: r.x1,
      y0: 0,
      y1: 1,
      yref: 'paper',
      fillcolor: TELEMETRY_COLORS.highOverlay,
      line: { width: 0 },
      layer: 'below',
    });
  });

  if (isErrorPlot || isScorePlot) {
    shapes.push({
      type: 'line',
      x0: 0,
      x1: 1,
      xref: 'paper',
      y0: 0,
      y1: 0,
      line: { color: TELEMETRY_COLORS.textDim, width: 1 },
    });
  }

  if (isScorePlot) {
    if (warningThreshold !== null && warningThreshold !== undefined && Number.isFinite(warningThreshold)) {
      shapes.push({
        type: 'line',
        x0: 0,
        x1: 1,
        xref: 'paper',
        y0: warningThreshold,
        y1: warningThreshold,
        line: { color: TELEMETRY_COLORS.thresholdWarning, width: 1.4, dash: 'dot' },
      });
    }
    if (threshold !== undefined && Number.isFinite(threshold)) {
      shapes.push({
        type: 'line',
        x0: 0,
        x1: 1,
        xref: 'paper',
        y0: threshold,
        y1: threshold,
        line: { color: TELEMETRY_COLORS.thresholdHigh, width: 1.7, dash: 'dash' },
      });
    }
  }

  if (isErrorPlot) {
    if (warningThreshold !== null && warningThreshold !== undefined && Number.isFinite(warningThreshold)) {
      shapes.push(
        {
          type: 'line',
          x0: 0,
          x1: 1,
          xref: 'paper',
          y0: warningThreshold,
          y1: warningThreshold,
          line: { color: TELEMETRY_COLORS.thresholdWarning, width: 1.2, dash: 'dot' },
        },
        {
          type: 'line',
          x0: 0,
          x1: 1,
          xref: 'paper',
          y0: -warningThreshold,
          y1: -warningThreshold,
          line: { color: TELEMETRY_COLORS.thresholdWarning, width: 1.2, dash: 'dot' },
        },
      );
    }
    if (threshold !== undefined && Number.isFinite(threshold)) {
      shapes.push(
        {
          type: 'line',
          x0: 0,
          x1: 1,
          xref: 'paper',
          y0: threshold,
          y1: threshold,
          line: { color: TELEMETRY_COLORS.thresholdHigh, width: 1.6, dash: 'dash' },
        },
        {
          type: 'line',
          x0: 0,
          x1: 1,
          xref: 'paper',
          y0: -threshold,
          y1: -threshold,
          line: { color: TELEMETRY_COLORS.thresholdHigh, width: 1.6, dash: 'dash' },
        },
      );
    }
  }

  // Selected vertical marker (persistent, subtle)
  if (selectedSample !== null) {
    const s = telemetry.find(t => t.SampleInLap === selectedSample);
    if (s) {
      shapes.push({
        type: 'line',
        x0: s[xCol],
        x1: s[xCol],
        y0: 0,
        y1: 1,
        yref: 'paper',
        line: { color: TELEMETRY_COLORS.cursorSelected, width: 1.4 },
      });
    }
  }

  // Hover/cursor vertical line (transient)
  if (cursorSample !== null && cursorSample !== selectedSample) {
    const s = telemetry.find(t => t.SampleInLap === cursorSample);
    if (s) {
      shapes.push({
        type: 'line',
        x0: s[xCol],
        x1: s[xCol],
        y0: 0,
        y1: 1,
        yref: 'paper',
        line: { color: TELEMETRY_COLORS.cursorHover, width: 1, dash: 'dot' },
      });
    }
  }

  const selected = selectedSample !== null ? telemetry.find(t => t.SampleInLap === selectedSample) : undefined;
  const latestValue = selected ? (selected[yCol] as number | null | undefined) : undefined;
  const chartHeight = chartClassName?.includes('chart-card--large') ? '260px' : '210px';

  const resolveSampleFromEvent = (event: any) => {
    const point = event?.points?.find((candidate: any) => candidate.customdata !== undefined);
    const rawSample = point?.customdata;
    const sample = Number(rawSample);
    return Number.isFinite(sample) ? sample : null;
  };

  return (
    <div
      className={`chart-card ${chartClassName ?? ''}`}
      style={{
        display: 'flex',
        flexDirection: 'column',
      }}
    >
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          marginBottom: '8px',
        }}
      >
        <div>
          <div style={{ fontSize: '14px', fontWeight: 600, color: TELEMETRY_COLORS.text }}>{title}</div>
          {latestValue !== undefined && (
            <div className="chart-card__value">
              {Number(latestValue).toFixed(yCol === 'RPM' ? 0 : 2)}
              {unit ? ` ${unit}` : ''}
            </div>
          )}
        </div>
        <div style={{ display: 'flex', gap: '10px', alignItems: 'center', fontSize: '10px', color: TELEMETRY_COLORS.textDim, fontFamily: 'Inter, system-ui, sans-serif' }}>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
            <span style={{ width: '14px', height: '2px', backgroundColor: colorActual }} /> Actual
          </span>
          {refCol && refTelemetry && refTelemetry.length > 0 && (
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
              <span
                style={{
                  width: '14px',
                  height: '0',
                  borderTop: `1.5px dashed ${TELEMETRY_COLORS.reference}`,
                }}
              />{' '}
              Ref
            </span>
          )}
        </div>
      </div>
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
          xaxis: {
            showgrid: true,
            gridcolor: TELEMETRY_COLORS.grid,
            zeroline: false,
            title: { text: xCol === 'Distance' ? 'Distance (m)' : 'Sample' },
          },
          yaxis: {
            showgrid: true,
            gridcolor: TELEMETRY_COLORS.grid,
            zeroline: false,
            range: yRange,
            fixedrange: false,
          },
          shapes,
        }}
        useResizeHandler={true}
        style={{ width: '100%', height: chartHeight }}
        config={{ displayModeBar: false }}
        onHover={(e: any) => {
          const sample = resolveSampleFromEvent(e);
          if (sample !== null) onHoverSample(sample);
        }}
        onUnhover={() => onHoverSample(null)}
        onClick={(e: any) => {
          const sample = resolveSampleFromEvent(e);
          if (sample !== null) onSelectSample(sample);
        }}
      />
    </div>
  );
};

interface TelemetryChartProps {
  lapDetail: LapDetail;
  globalState: GlobalState;
  cursorSample: number | null;
  selectedSample: number | null;
  onHoverSample: (sample: number | null) => void;
  onSelectSample: (sample: number | null) => void;
}

export const TelemetryChart: React.FC<TelemetryChartProps> = ({
  lapDetail,
  globalState,
  cursorSample,
  selectedSample,
  onHoverSample,
  onSelectSample,
}) => {
  const telemetry = lapDetail.telemetry;
  const refTelemetry = lapDetail.reference_telemetry;

  if (!telemetry || telemetry.length === 0) {
    return <div className="panel flex justify-center items-center text-muted">No telemetry data.</div>;
  }

  const warningThreshold = globalState.thresholds.visual_warning_threshold ?? null;
  const threshold = globalState.thresholds.threshold;

  return (
    <div
      style={{
        display: 'grid',
      }}
      className="telemetry-grid"
      onMouseLeave={() => onHoverSample(null)}
    >
      <div className="telemetry-grid__span-3">
        <TelemetryMiniChart
          title="Speed (km/h)"
          yCol="Speed"
          refCol="Speed"
          unit="km/h"
          telemetry={telemetry}
          refTelemetry={refTelemetry}
          cursorSample={cursorSample}
          selectedSample={selectedSample}
          onHoverSample={onHoverSample}
          onSelectSample={onSelectSample}
          chartClassName="chart-card--large"
        />
      </div>
      <div className="telemetry-grid__span-3">
        <TelemetryMiniChart
          title="Anomaly score"
          yCol="anomaly_score"
          unit="score"
          telemetry={telemetry}
          refTelemetry={refTelemetry}
          cursorSample={cursorSample}
          selectedSample={selectedSample}
          onHoverSample={onHoverSample}
          onSelectSample={onSelectSample}
          isScorePlot={true}
          threshold={threshold}
          warningThreshold={warningThreshold}
          chartClassName="chart-card--large chart-card--score"
        />
      </div>
      <div className="telemetry-grid__span-2">
        <TelemetryMiniChart
          title="Throttle (%)"
          yCol="Throttle"
          refCol="Throttle"
          unit="%"
          yRange={[0, 100]}
          telemetry={telemetry}
          refTelemetry={refTelemetry}
          cursorSample={cursorSample}
          selectedSample={selectedSample}
          onHoverSample={onHoverSample}
          onSelectSample={onSelectSample}
        />
      </div>
      <div className="telemetry-grid__span-2">
        <TelemetryMiniChart
          title="Brake"
          yCol="Brake"
          refCol="Brake"
          yRange={[0, 1.05]}
          telemetry={telemetry}
          refTelemetry={refTelemetry}
          cursorSample={cursorSample}
          selectedSample={selectedSample}
          onHoverSample={onHoverSample}
          onSelectSample={onSelectSample}
        />
      </div>
      <div className="telemetry-grid__span-2">
        <TelemetryMiniChart
          title="RPM"
          yCol="RPM"
          refCol="RPM"
          unit="rpm"
          telemetry={telemetry}
          refTelemetry={refTelemetry}
          cursorSample={cursorSample}
          selectedSample={selectedSample}
          onHoverSample={onHoverSample}
          onSelectSample={onSelectSample}
        />
      </div>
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
    </div>
  );
};
