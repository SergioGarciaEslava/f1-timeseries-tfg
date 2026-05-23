import React from 'react';
import { TelemetrySample } from '../data/types';

interface DistanceTimelineBarProps {
  telemetry: TelemetrySample[];
  selectedSample: number | null;
  onSelectSample: (sample: number | null) => void;
}

type Region = {
  left: string;
  width: string;
  color: string;
  key: number;
};

function getSeverityColor(severity: 'high' | 'warning') {
  return severity === 'high'
    ? 'var(--severity-high)'
    : 'var(--severity-warning)';
}

function findNearestSample(telemetry: TelemetrySample[], distance: number) {
  let nearest: TelemetrySample | null = null;
  let nearestDelta = Number.POSITIVE_INFINITY;

  for (const sample of telemetry) {
    if (sample.Distance === null || sample.Distance === undefined) continue;
    const delta = Math.abs(sample.Distance - distance);
    if (delta < nearestDelta) {
      nearest = sample;
      nearestDelta = delta;
    }
  }

  return nearest?.SampleInLap ?? null;
}

const DistanceTimelineBarInner: React.FC<DistanceTimelineBarProps> = ({
  telemetry,
  selectedSample,
  onSelectSample,
}) => {
  if (!telemetry || telemetry.length === 0) return null;

  const distances = telemetry
    .map(t => t.Distance)
    .filter((d): d is number => d !== null && d !== undefined);
  if (distances.length === 0) return null;

  const minD = Math.min(...distances);
  const maxD = Math.max(...distances);
  const range = maxD - minD || 1;
  const getLeftNumber = (d: number) => ((d - minD) / range) * 100;
  const getLeft = (d: number) => `${getLeftNumber(d)}%`;
  const selectedPoint = telemetry.find(t => t.SampleInLap === selectedSample);
  const selectedDist = selectedPoint?.Distance;

  const regions: Region[] = [];
  let currentRegion: { start: number; end: number; severity: 'high' | 'warning' } | null = null;

  for (let i = 0; i < telemetry.length; i++) {
    const sample = telemetry[i];
    const severity = sample.severity?.toLowerCase();
    const distance = sample.Distance;
    const isAnomalous = severity === 'high' || severity === 'warning';

    if (isAnomalous && distance !== null && distance !== undefined) {
      if (!currentRegion || currentRegion.severity !== severity) {
        if (currentRegion) {
          regions.push({
            left: getLeft(currentRegion.start),
            width: `${Math.max(getLeftNumber(currentRegion.end) - getLeftNumber(currentRegion.start), 0.7)}%`,
            color: getSeverityColor(currentRegion.severity),
            key: currentRegion.start,
          });
        }
        currentRegion = { start: distance, end: distance, severity };
      } else {
        currentRegion.end = distance;
      }
    } else if (currentRegion) {
      regions.push({
        left: getLeft(currentRegion.start),
        width: `${Math.max(getLeftNumber(currentRegion.end) - getLeftNumber(currentRegion.start), 0.7)}%`,
        color: getSeverityColor(currentRegion.severity),
        key: currentRegion.start,
      });
      currentRegion = null;
    }
  }

  if (currentRegion) {
    regions.push({
      left: getLeft(currentRegion.start),
      width: `${Math.max(getLeftNumber(currentRegion.end) - getLeftNumber(currentRegion.start), 0.7)}%`,
      color: getSeverityColor(currentRegion.severity),
      key: currentRegion.start,
    });
  }

  const sectors = [1, 2].map(index => minD + (range * index) / 3);
  const ticks: number[] = [];
  const tickStep = 1000;
  const startTick = Math.ceil(minD / tickStep) * tickStep;
  for (let distance = startTick; distance <= maxD; distance += tickStep) {
    ticks.push(distance);
  }

  return (
    <div className="distance-timeline">
      <div className="distance-timeline__header">
        <span>Anomaly regions</span>
        <span className="font-mono text-text">{maxD.toFixed(0)}m lap trace</span>
      </div>
      <button
        type="button"
        className="distance-timeline__track"
        aria-label="Select sample by lap distance"
        onClick={event => {
          const rect = event.currentTarget.getBoundingClientRect();
          const ratio = Math.min(Math.max((event.clientX - rect.left) / rect.width, 0), 1);
          const distance = minD + ratio * range;
          onSelectSample(findNearestSample(telemetry, distance));
        }}
      >
        {regions.map(region => (
          <span
            key={region.key}
            className="distance-timeline__region"
            style={{ left: region.left, width: region.width, backgroundColor: region.color }}
          />
        ))}
        {sectors.map((sector, index) => (
          <span
            key={sector}
            className="distance-timeline__sector"
            style={{ left: getLeft(sector) }}
          >
            S{index + 2}
          </span>
        ))}
        {selectedDist !== undefined && (
          <span className="distance-timeline__selected" style={{ left: getLeft(selectedDist) }} />
        )}
        {ticks.map(tick => (
          <span key={tick} className="distance-timeline__tick" style={{ left: getLeft(tick) }} />
        ))}
      </button>
      <div className="distance-timeline__labels">
        {ticks.map(tick => (
          <span key={tick} style={{ left: getLeft(tick) }}>
            {tick}m
          </span>
        ))}
      </div>
    </div>
  );
};

export const DistanceTimelineBar = React.memo(DistanceTimelineBarInner);
