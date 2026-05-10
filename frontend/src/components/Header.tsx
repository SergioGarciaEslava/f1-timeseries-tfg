import React from 'react';
import { GlobalState } from '../data/types';
import { formatNumber, formatPercent } from '../utils/formatters';
import { Activity } from 'lucide-react';

interface HeaderProps {
  globalState: GlobalState | null;
}

export const Header: React.FC<HeaderProps> = ({ globalState }) => {
  if (!globalState) return <header className="panel" style={{ borderRadius: 0, borderTop: 0, borderLeft: 0, borderRight: 0 }}><div className="text-muted">Loading...</div></header>;

  const anomalyRate = globalState.total_samples > 0
    ? globalState.total_anomalous_samples / globalState.total_samples
    : 0;

  const anomalyRateColor =
    anomalyRate >= 0.05
      ? 'var(--severity-high)'
      : anomalyRate >= 0.02
      ? 'var(--severity-warning)'
      : 'var(--text)';

  return (
    <header className="flex items-center justify-between" style={{ padding: '20px 0', marginBottom: '16px', borderBottom: '1px solid var(--border)' }}>
      <div className="flex items-center gap-md">
        <Activity size={24} color="var(--accent-soft)" />
        <div>
          <h1 style={{ fontSize: '18px', fontWeight: 600, letterSpacing: '0.02em', color: 'var(--text)' }}>F1 Anomaly Detection</h1>
        </div>
      </div>

      <div className="flex items-center gap-xl text-md" style={{ fontSize: '15px' }}>
        <div className="flex flex-col items-start" style={{ paddingLeft: '24px', borderLeft: '1px solid var(--border)' }}>
          <span className="text-dim text-xs uppercase tracking-wider" style={{ fontSize: '13px', marginBottom: '2px' }}>Active Model</span>
          <span className="font-medium" style={{ fontSize: '16px', color: 'var(--accent-soft)' }}>{globalState.active_model}</span>
        </div>
        <div className="flex flex-col items-start" style={{ paddingLeft: '24px', borderLeft: '1px solid var(--border)' }}>
          <span className="text-dim text-xs uppercase tracking-wider" style={{ fontSize: '13px', marginBottom: '2px' }}>Threshold</span>
          <span className="font-medium text-text" style={{ fontSize: '16px' }}>{formatNumber(globalState.thresholds.threshold)}</span>
        </div>
        <div className="flex flex-col items-start" style={{ paddingLeft: '24px', borderLeft: '1px solid var(--border)' }}>
          <span className="text-dim text-xs uppercase tracking-wider" style={{ fontSize: '13px', marginBottom: '2px' }}>Analyzed Laps</span>
          <span className="font-medium" style={{ fontSize: '16px' }}>{globalState.total_analyzed_laps.toLocaleString()}</span>
        </div>
        <div className="flex flex-col items-start" style={{ paddingLeft: '24px', borderLeft: '1px solid var(--border)' }}>
          <span className="text-dim text-xs uppercase tracking-wider" style={{ fontSize: '13px', marginBottom: '2px' }}>Anomaly Rate</span>
          <span className="font-medium" style={{ fontSize: '16px', color: anomalyRateColor }}>{formatPercent(anomalyRate, 2)}</span>
        </div>
      </div>
    </header>
  );
};
