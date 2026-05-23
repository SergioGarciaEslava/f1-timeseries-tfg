import React from 'react';
import { GlobalState } from '../data/types';
import { formatNumber } from '../utils/formatters';

interface ModelMetricsPanelProps {
  globalState: GlobalState;
}

const ModelMetricsPanelInner: React.FC<ModelMetricsPanelProps> = ({ globalState }) => {
  const metrics = globalState.model_metrics;
  const selection = globalState.model_selection || [];

  if (!metrics || metrics.length === 0) {
    return (
      <div className="text-muted" style={{ padding: 'var(--spacing-md) 0', fontSize: '13px' }}>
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
    <div>
      <div className="kicker" style={{ marginBottom: '12px' }}>Model Metrics &amp; Selection</div>

      <div style={{ overflowX: 'auto' }}>
        <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'right', fontSize: '12px', fontFamily: 'var(--font-body)' }}>
          <thead>
            <tr style={{ color: 'var(--text-muted)', borderBottom: '1px solid var(--border-medium)' }}>
              <th style={{ textAlign: 'left', paddingBottom: '8px', fontWeight: 500, fontFamily: 'var(--font-display)', fontSize: '12px', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Model</th>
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
                <tr key={m.model} style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                  <td style={{ textAlign: 'left', padding: '7px 4px', color: isActive ? 'var(--text)' : 'var(--text-muted)', fontWeight: isActive ? 600 : 400 }}>
                    {m.model} {isActive && <span style={{ color: 'var(--accent)', marginLeft: '4px' }}>★</span>}
                  </td>
                  <td style={{ padding: '7px 4px', color: isActive ? 'var(--text)' : 'var(--text-muted)' }}>{formatNumber(m.RMSE, 3)}</td>
                  <td style={{ padding: '7px 4px', color: isActive ? 'var(--text)' : 'var(--text-muted)' }}>{formatNumber(m.MAE, 3)}</td>
                  <td style={{ padding: '7px 4px', color: m.R2 > 0.9 ? 'var(--severity-normal)' : m.R2 > 0.75 ? 'var(--text)' : 'var(--severity-warning)' }}>
                    {formatNumber(m.R2, 3)}
                  </td>
                  <td style={{ padding: '7px 4px', color: isActive ? 'var(--text)' : 'var(--text-muted)' }}>
                    {formatNumber(m.selection_rmse_cv, 4)}
                  </td>
                  <td style={{ padding: '7px 4px', color: 'var(--text-muted)', fontSize: '12px' }}>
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
          <div className="kicker" style={{ marginTop: '16px', marginBottom: '8px', fontSize: '12px' }}>Active Optuna Hyperparameters</div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '4px', fontSize: '12px', fontFamily: 'var(--font-body)' }}>
            {Object.entries(globalState.optuna_best_params[globalState.active_model])
              .filter(([key]) => key !== 'best_rmse_cv')
              .map(([key, value]) => (
                <div key={key} style={{ display: 'flex', justifyContent: 'space-between', padding: '3px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                  <span style={{ color: 'var(--text-muted)' }}>{key}</span>
                  <span style={{ color: 'var(--text-muted)' }}>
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

export const ModelMetricsPanel = React.memo(ModelMetricsPanelInner);
