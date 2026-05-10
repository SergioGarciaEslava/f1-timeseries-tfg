import React from 'react';
import { GlobalState } from '../data/types';
import { formatNumber } from '../utils/formatters';

interface ModelMetricsPanelProps {
  globalState: GlobalState;
}

export const ModelMetricsPanel: React.FC<ModelMetricsPanelProps> = ({ globalState }) => {
  const metrics = globalState.model_metrics;
  const selection = globalState.model_selection || [];

  if (!metrics || metrics.length === 0) {
    return (
      <div className="panel flex items-center justify-center text-muted" style={{ padding: 'var(--spacing-md)' }}>
        No model metrics available.
      </div>
    );
  }

  const merged = metrics.map(m => {
    const sel = selection.find(s => s.model === m.model);
    return {
      ...m,
      selection_rmse_cv: sel?.selection_rmse_cv,
      selection_source: sel?.selection_source,
    };
  });

  return (
    <div className="panel" style={{ padding: 'var(--spacing-md)' }}>
      <div style={{ fontSize: '12px', textTransform: 'uppercase', letterSpacing: '0.08em', color: 'var(--text-dim)', marginBottom: '12px' }}>
        Model Metrics & Selection
      </div>

      <div style={{ overflowX: 'auto' }}>
        <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'right', fontSize: '12px' }}>
          <thead>
            <tr style={{ color: 'var(--text-muted)', borderBottom: '1px solid var(--border)' }}>
              <th style={{ textAlign: 'left', paddingBottom: '8px', fontWeight: 500 }}>Model</th>
              <th style={{ paddingBottom: '8px', fontWeight: 500 }}>Test RMSE</th>
              <th style={{ paddingBottom: '8px', fontWeight: 500 }}>MAE</th>
              <th style={{ paddingBottom: '8px', fontWeight: 500 }}>R²</th>
              <th style={{ paddingBottom: '8px', fontWeight: 500 }}>Sel. RMSE</th>
              <th style={{ paddingBottom: '8px', fontWeight: 500 }}>Source</th>
            </tr>
          </thead>
          <tbody>
            {merged.map((m) => {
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
                  <td style={{ padding: '8px 4px', fontFamily: 'ui-monospace, monospace', color: isActive ? 'var(--text)' : 'inherit' }}>
                    {formatNumber(m.selection_rmse_cv, 4)}
                  </td>
                  <td style={{ padding: '8px 4px', color: 'var(--text-dim)' }}>
                    {m.selection_source}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {globalState.optuna_best_params && globalState.active_model in globalState.optuna_best_params && (
        <>
          <div style={{ fontSize: '12px', textTransform: 'uppercase', letterSpacing: '0.08em', color: 'var(--text-dim)', marginTop: '16px', marginBottom: '8px' }}>
            Active Optuna Hyperparameters
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '4px', fontSize: '12px' }}>
            {Object.entries(globalState.optuna_best_params[globalState.active_model])
              .filter(([key]) => key !== 'best_rmse_cv')
              .map(([key, value]) => (
                <div key={key} style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--text-muted)' }}>{key}</span>
                  <span style={{ fontFamily: 'ui-monospace, monospace', color: 'var(--text-dim)' }}>
                    {typeof value === 'number' ? value.toFixed(4) : String(value)}
                  </span>
                </div>
              ))}
          </div>
        </>
      )}
    </div>
  );
};
