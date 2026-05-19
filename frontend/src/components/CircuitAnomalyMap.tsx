import React, { useMemo } from 'react';
import { TelemetrySample } from '../data/types';

interface CircuitAnomalyMapProps {
  telemetry: TelemetrySample[];
  selectedSample: number | null;
  hoverSample: number | null;
  onHoverSample: (sample: number | null) => void;
  onSelectSample: (sample: number | null) => void;
}

const CANVAS_W = 1000;
const CANVAS_H = 560;
const PADDING = 28;
const SMOOTHING = 0.18;

type Severity = 'normal' | 'warning' | 'high';
type ScoreBand = 'base' | 'low' | 'medium' | 'warning' | 'high';

type Pt = {
  x: number;
  y: number;
  sample: number;
  distance: number | null;
  severity: Severity;
  anomalyScore: number;
  threshold: number | null;
  speed: number | null;
  throttle: number | null;
  brake: number | null;
  rpm: number | null;
  predictionError: number;
};

function clamp(value: number, min = 0, max = 1) {
  return Math.min(Math.max(value, min), max);
}

function normalizeSeverity(severity: string | undefined): Severity {
  const normalized = severity?.toLowerCase();
  if (normalized === 'high') return 'high';
  if (normalized === 'warning') return 'warning';
  return 'normal';
}

function scoreRatio(point: Pt, fallbackMaxScore: number) {
  const denominator =
    point.threshold && Number.isFinite(point.threshold) && point.threshold > 0
      ? point.threshold
      : fallbackMaxScore || 1;
  return clamp(point.anomalyScore / denominator, 0, 1.35);
}

function scoreBand(point: Pt, fallbackMaxScore: number): ScoreBand {
  if (point.severity === 'high') return 'high';
  if (point.severity === 'warning') return 'warning';

  const ratio = scoreRatio(point, fallbackMaxScore);
  if (ratio > 0.55) return 'medium';
  if (ratio > 0.25) return 'low';
  return 'base';
}

function bandColor(band: ScoreBand) {
  if (band === 'high') return 'var(--severity-high)';
  if (band === 'warning') return 'var(--severity-warning)';
  if (band === 'medium') return 'var(--score-medium)';
  if (band === 'low') return 'var(--score-low)';
  return 'var(--text-muted)';
}

function bandOpacity(band: ScoreBand) {
  if (band === 'high') return 1;
  if (band === 'warning') return 1;
  if (band === 'medium') return 0.94;
  if (band === 'low') return 0.78;
  return 0.35;
}

function bandWidth(band: ScoreBand) {
  if (band === 'high') return 15;
  if (band === 'warning') return 14;
  if (band === 'medium') return 13;
  return 12;
}

function pointLabel(point: Pt | undefined) {
  if (!point) return '-';
  if (point.distance !== null && point.distance !== undefined) {
    return `${point.distance.toFixed(0)} m`;
  }
  return `Sample ${point.sample}`;
}

function smoothSegmentPath(points: Pt[], index: number) {
  const count = points.length;
  const p0 = points[(index - 1 + count) % count];
  const p1 = points[index % count];
  const p2 = points[(index + 1) % count];
  const p3 = points[(index + 2) % count];

  const cp1x = p1.x + (p2.x - p0.x) * SMOOTHING;
  const cp1y = p1.y + (p2.y - p0.y) * SMOOTHING;
  const cp2x = p2.x - (p3.x - p1.x) * SMOOTHING;
  const cp2y = p2.y - (p3.y - p1.y) * SMOOTHING;

  return [
    `M ${p1.x.toFixed(2)} ${p1.y.toFixed(2)}`,
    `C ${cp1x.toFixed(2)} ${cp1y.toFixed(2)}, ${cp2x.toFixed(2)} ${cp2y.toFixed(2)}, ${p2.x.toFixed(2)} ${p2.y.toFixed(2)}`,
  ].join(' ');
}

function smoothPath(points: Pt[]) {
  if (points.length === 0) return '';
  if (points.length === 1) return `M ${points[0].x.toFixed(2)} ${points[0].y.toFixed(2)}`;

  const commands = [`M ${points[0].x.toFixed(2)} ${points[0].y.toFixed(2)}`];
  for (let index = 0; index < points.length; index++) {
    const segment = smoothSegmentPath(points, index).replace(/^M [^C]+ /, '');
    commands.push(segment);
  }
  commands.push('Z');
  return commands.join(' ');
}

function sampleHighlightPath(points: Pt[], sample: number | null) {
  if (sample === null || points.length < 2) return '';

  const pointIndex = points.findIndex(point => point.sample === sample);
  if (pointIndex < 0) return '';

  const segmentPaths: string[] = [];
  for (let index = pointIndex - 1; index <= pointIndex + 1; index++) {
    segmentPaths.push(smoothSegmentPath(points, (index + points.length) % points.length));
  }

  return segmentPaths.join(' ');
}

export const CircuitAnomalyMap: React.FC<CircuitAnomalyMapProps> = ({
  telemetry,
  selectedSample,
  hoverSample,
  onHoverSample,
  onSelectSample,
}) => {
  const data = useMemo(() => {
    const valid = telemetry.filter(t => t.X !== null && t.Y !== null);
    if (valid.length === 0) return null;

    const xs = valid.map(t => t.X!);
    const ys = valid.map(t => t.Y!);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    const rangeX = Math.max(maxX - minX, 1e-9);
    const rangeY = Math.max(maxY - minY, 1e-9);

    const scale = Math.min(
      (CANVAS_W - 2 * PADDING) / rangeX,
      (CANVAS_H - 2 * PADDING) / rangeY,
    );
    const offsetX = (CANVAS_W - rangeX * scale) / 2;
    const offsetY = (CANVAS_H - rangeY * scale) / 2;

    const points: Pt[] = valid.map(sample => ({
      x: (sample.X! - minX) * scale + offsetX,
      y: (maxY - sample.Y!) * scale + offsetY,
      sample: sample.SampleInLap,
      distance: sample.Distance,
      severity: normalizeSeverity(sample.severity),
      anomalyScore: sample.anomaly_score ?? 0,
      threshold: sample.threshold ?? null,
      speed: sample.Speed,
      throttle: sample.Throttle,
      brake: sample.Brake,
      rpm: sample.RPM,
      predictionError: sample.prediction_error ?? 0,
    }));

    const pointBySample: Record<number, Pt> = {};
    points.forEach(point => {
      pointBySample[point.sample] = point;
    });

    const maxScore = Math.max(...points.map(point => point.anomalyScore), 1);
    const basePath = smoothPath(points);

    return { points, pointBySample, maxScore, basePath };
  }, [telemetry]);

  if (!data) {
    return (
      <div className="flex justify-center items-center text-muted" style={{ height: '100%' }}>
        No coordinate data (X,Y) for map.
      </div>
    );
  }

  const { points, pointBySample, maxScore, basePath } = data;
  const selectedPoint = selectedSample !== null ? pointBySample[selectedSample] ?? null : null;
  const hoverPoint = hoverSample !== null ? pointBySample[hoverSample] ?? null : null;
  const focusPoint = hoverPoint ?? selectedPoint ?? undefined;
  const selectedPath = sampleHighlightPath(points, selectedSample);
  const hoverPath =
    hoverSample !== null && hoverSample !== selectedSample
      ? sampleHighlightPath(points, hoverSample)
      : '';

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

  return (
    <div className="circuit-map">
      <svg
        className="circuit-map__svg"
        viewBox={`0 0 ${CANVAS_W} ${CANVAS_H}`}
        preserveAspectRatio="xMidYMid meet"
        role="img"
        aria-label="Circuit map colored by anomaly score"
        onMouseLeave={() => onHoverSample(null)}
      >
        <defs>
          <filter id="track-soft-shadow" x="-20%" y="-20%" width="140%" height="140%">
            <feDropShadow dx="0" dy="8" stdDeviation="8" floodColor="rgba(255,255,255,0.08)" floodOpacity="1" />
          </filter>
        </defs>

        <path
          d={basePath}
          fill="none"
          stroke="var(--border-strong)"
          strokeWidth={22}
          strokeLinecap="round"
          strokeLinejoin="round"
          filter="url(#track-soft-shadow)"
          opacity={0.75}
        />
        <path
          d={basePath}
          fill="none"
          stroke="var(--text-muted)"
          strokeWidth={16}
          strokeLinecap="round"
          strokeLinejoin="round"
          opacity={0.55}
        />

        {points.map((point, index) => {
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
        })}

        {hoverPath && (
          <path
            d={hoverPath}
            fill="none"
            stroke="var(--text-muted)"
            strokeWidth={20}
            strokeLinecap="butt"
            strokeLinejoin="round"
            opacity={0.35}
            style={{ pointerEvents: 'none' }}
          />
        )}

        {selectedPath && (
          <path
            d={selectedPath}
            fill="none"
            stroke="var(--text)"
            strokeWidth={22}
            strokeLinecap="butt"
            strokeLinejoin="round"
            opacity={0.45}
            style={{ pointerEvents: 'none' }}
          />
        )}

        {points.map(point => (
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
        ))}

        {focusPoint && (
          <foreignObject x={tx} y={ty} width={tooltipW} height={tooltipH} style={{ pointerEvents: 'none' }}>
            <div className="circuit-tooltip">
              <div className="circuit-tooltip__top">
                <span>{hoverPoint ? 'Hover sample' : 'Selected sample'}</span>
                <strong>{pointLabel(focusPoint)}</strong>
              </div>
              <div className="circuit-tooltip__score">
                <span>Anomaly score</span>
                <strong>{focusPoint.anomalyScore.toFixed(3)}</strong>
              </div>
              <div className="circuit-tooltip__grid">
                <span>Speed</span>
                <b>{focusPoint.speed?.toFixed(1) ?? '-'} km/h</b>
                <span>Throttle</span>
                <b>{focusPoint.throttle?.toFixed(1) ?? '-'}%</b>
                <span>Brake</span>
                <b>{focusPoint.brake ?? '-'}</b>
                <span>Error</span>
                <b>{focusPoint.predictionError.toFixed(3)}</b>
              </div>
            </div>
          </foreignObject>
        )}
      </svg>

      <div className="circuit-map__legend" aria-hidden="true">
        <span><i className="legend-line legend-line--track" />Track</span>
        <span><i className="legend-line legend-line--score" />Score intensity</span>
        <span><i className="legend-line legend-line--warning" />Warning</span>
        <span><i className="legend-line legend-line--high" />High</span>
        <span><i className="legend-line legend-line--selected" />Selected</span>
      </div>
    </div>
  );
};
