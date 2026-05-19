import React from 'react';
import { TelemetrySample, ReferenceMetadata } from '../data/types';
import { formatNumber } from '../utils/formatters';
import { SeverityBadge } from './SeverityBadge';

interface SelectedAnomalyPanelProps {
  sample: TelemetrySample | undefined;
  referenceTelemetry: TelemetrySample[];
  referenceMetadata: ReferenceMetadata | null;
}

const SIGNALS: Array<{ key: keyof TelemetrySample; label: string; unit: string }> = [
  { key: 'Speed', label: 'Speed', unit: 'km/h' },
  { key: 'Throttle', label: 'Throttle', unit: '%' },
  { key: 'Brake', label: 'Brake', unit: '' },
  { key: 'RPM', label: 'RPM', unit: 'rpm' },
];

function findReferenceSample(
  sample: TelemetrySample | undefined,
  referenceTelemetry: TelemetrySample[],
) {
  if (!sample || sample.Distance === null || sample.Distance === undefined) return undefined;

  let nearest: TelemetrySample | undefined;
  let nearestDelta = Number.POSITIVE_INFINITY;
  referenceTelemetry.forEach(referenceSample => {
    if (referenceSample.Distance === null || referenceSample.Distance === undefined) return;
    const delta = Math.abs(referenceSample.Distance - sample.Distance);
    if (delta < nearestDelta) {
      nearest = referenceSample;
      nearestDelta = delta;
    }
  });

  return nearest;
}

function severityColor(severity: string | undefined) {
  const normalized = severity?.toLowerCase();
  if (normalized === 'high') return 'var(--severity-high)';
  if (normalized === 'warning') return 'var(--severity-warning)';
  return 'var(--severity-normal)';
}

export const SelectedAnomalyPanel: React.FC<SelectedAnomalyPanelProps> = ({
  sample,
  referenceTelemetry,
  referenceMetadata,
}) => {
  const referenceSample = findReferenceSample(sample, referenceTelemetry);

  if (!sample) {
    return (
      <div>
        <div className="kicker" style={{ marginBottom: '12px' }}>Selected anomaly</div>
        <div className="empty-panel-copy" style={{ textAlign: 'left', padding: '12px 0' }}>
          Select a sample on the circuit or telemetry to inspect it.
        </div>
      </div>
    );
  }

  return (
    <div>
      <div className="kicker" style={{ marginBottom: '12px' }}>Selected anomaly</div>
      {referenceMetadata && (
        <div style={{ fontSize: '12px', color: 'var(--text-muted)', marginBottom: '12px', fontFamily: 'var(--font-body)' }}>
          Reference: {referenceMetadata.Driver} · {referenceMetadata.GP} · Lap {referenceMetadata.LapNumber}
        </div>
      )}

      <div className="selected-anomaly-panel__summary" style={{ paddingBottom: 'var(--spacing-md)', marginBottom: 'var(--spacing-md)', borderBottom: '1px solid var(--border-subtle)' }}>
        <div>
          <span className="metric-label">Distance</span>
          <strong className="font-mono" style={{ display: 'block', marginTop: '4px', fontSize: '15px' }}>{formatNumber(sample.Distance, 1)}m</strong>
        </div>
        <div>
          <span className="metric-label">Sample</span>
          <strong className="font-mono" style={{ display: 'block', marginTop: '4px', fontSize: '15px' }}>{sample.SampleInLap}</strong>
        </div>
        <div className="selected-anomaly-panel__badge" style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end' }}>
          <span className="metric-label">Severity</span>
          <div style={{ marginTop: '4px' }}>
            <SeverityBadge severity={sample.severity} />
          </div>
        </div>
      </div>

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

      <div className="selected-anomaly-panel__telemetry">
        {SIGNALS.map(signal => {
          const currentValue = sample[signal.key] as number | null | undefined;
          const referenceValue = referenceSample?.[signal.key] as number | null | undefined;
          const delta =
            currentValue !== null && currentValue !== undefined &&
            referenceValue !== null && referenceValue !== undefined
              ? currentValue - referenceValue
              : null;

          return (
            <div key={String(signal.key)} className="signal-metric">
              <span className="metric-label">{signal.label}</span>
              <strong className="font-mono">
                {formatNumber(currentValue, signal.key === 'RPM' ? 0 : 1)}
                {signal.unit ? ` ${signal.unit}` : ''}
              </strong>
              {delta !== null && (
                <small className="font-mono" style={{ color: 'var(--text-muted)' }}>
                  {delta >= 0 ? '+' : ''}{formatNumber(delta, signal.key === 'RPM' ? 0 : 1)} vs ref
                </small>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};
