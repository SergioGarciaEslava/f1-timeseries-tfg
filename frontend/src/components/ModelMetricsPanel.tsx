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
                    {m.model} {isActive && <span style={{ color: 'var(--accent-soft)', marginLeft: '4px' }}>★</span>}
                  </td>
                  <td style={{ padding: '8px 4px', fontFamily: 'ui-monospace, monospace', color: isActive ? 'var(--text)' : 'inherit' }}>{formatNumber(m.RMSE, 3)}</td>
                  <td style={{ padding: '8px 4px', fontFamily: 'ui-monospace, monospace', color: isActive ? 'var(--text)' : 'inherit' }}>{formatNumber(m.MAE, 3)}</td>
                  <td style={{ padding: '8px 4px', fontFamily: 'ui-monospace, monospace', color: m.R2 > 0.9 ? 'var(--severity-normal)' : m.R2 > 0.75 ? 'var(--text)' : 'var(--severity-warning)' }}>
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
