import React from 'react';
import { GlobalState } from '../data/types';
import { formatNumber, formatPercent } from '../utils/formatters';

interface HeaderProps {
  globalState: GlobalState | null;
}

export const Header: React.FC<HeaderProps> = ({ globalState }) => {
  if (!globalState) return null;

  const anomalyRate = globalState.total_samples > 0
    ? globalState.total_anomalous_samples / globalState.total_samples
    : 0;

  const rateColor =
    anomalyRate >= 0.05 ? 'var(--severity-high)' :
    anomalyRate >= 0.02 ? 'var(--severity-warning)' :
    'var(--text-muted)';

  return (
    <header style={{
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'space-between',
      padding: '16px 0',
      borderBottom: '1px solid var(--border-subtle)',
      fontFamily: 'var(--font-body)',
    }}>
      <div style={{ display: 'flex', alignItems: 'baseline', gap: '12px' }}>
        <h1 style={{
          fontFamily: 'var(--font-display)',
          fontSize: '22px',
          fontWeight: 700,
          letterSpacing: '0.06em',
          textTransform: 'uppercase',
          color: 'var(--text)',
          lineHeight: 1,
        }}>
          F1 Anomaly Detection
        </h1>
        <span style={{
          fontSize: '13px',
          color: 'var(--text-muted)',
          letterSpacing: '0.04em',
          textTransform: 'uppercase',
        }}>
          Telemetry Inspector
        </span>
      </div>

      <div style={{
        display: 'flex',
        alignItems: 'baseline',
        gap: '24px',
        fontSize: '12px',
      }}>
        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end' }}>
          <span style={{ fontSize: '12px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.06em', fontFamily: 'var(--font-display)' }}>Model</span>
          <span style={{ color: 'var(--accent)', fontWeight: 600, fontFamily: 'var(--font-body)' }}>{globalState.active_model}</span>
        </div>
        <div style={{ width: '1px', height: '20px', background: 'var(--border-subtle)' }} />
        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end' }}>
          <span style={{ fontSize: '12px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.06em', fontFamily: 'var(--font-display)' }}>Threshold</span>
          <span style={{ color: 'var(--text)', fontFamily: 'var(--font-body)' }}>{formatNumber(globalState.thresholds.threshold)}</span>
        </div>
        <div style={{ width: '1px', height: '20px', background: 'var(--border-subtle)' }} />
        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end' }}>
          <span style={{ fontSize: '12px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.06em', fontFamily: 'var(--font-display)' }}>Laps</span>
          <span style={{ color: 'var(--text)', fontFamily: 'var(--font-body)' }}>{globalState.total_analyzed_laps.toLocaleString()}</span>
        </div>
        <div style={{ width: '1px', height: '20px', background: 'var(--border-subtle)' }} />
        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end' }}>
          <span style={{ fontSize: '12px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.06em', fontFamily: 'var(--font-display)' }}>Anomaly Rate</span>
          <span style={{ color: rateColor, fontFamily: 'var(--font-body)', fontWeight: 600 }}>{formatPercent(anomalyRate, 2)}</span>
        </div>
      </div>
    </header>
  );
};
