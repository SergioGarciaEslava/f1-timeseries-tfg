import React from 'react';
import { ShapLocal } from '../data/types';
import { formatNumber } from '../utils/formatters';

interface ExplainabilityPanelProps {
  shapLocal: ShapLocal[];
}

const ExplainabilityPanelInner: React.FC<ExplainabilityPanelProps> = ({ shapLocal }) => {
  if (!shapLocal || shapLocal.length === 0) {
    return (
      <div style={{ padding: 'var(--spacing-md) 0', textAlign: 'center' }}>
        <div className="kicker" style={{ marginBottom: '4px' }}>Explainability</div>
        <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
          SHAP values not generated for this model run.
        </div>
      </div>
    );
  }

  const maxAbsShap = Math.max(...shapLocal.map(s => Math.abs(s.shap_value)));

  return (
    <div>
      <div className="kicker" style={{ marginBottom: '12px' }}>Feature Contributions (SHAP)</div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
        {shapLocal.map((s, idx) => {
          const isPositive = s.shap_value >= 0;
          const width = maxAbsShap > 0 ? (Math.abs(s.shap_value) / maxAbsShap) * 100 : 0;
          const color = isPositive ? 'var(--series-predicted)' : 'var(--cyan-muted)';

          return (
            <div key={idx} style={{ display: 'flex', alignItems: 'center', fontSize: '12px', fontFamily: 'var(--font-body)' }}>
              <div style={{ width: '90px', textAlign: 'right', paddingRight: '10px', color: 'var(--text-muted)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                {s.feature}
              </div>
              <div style={{ flex: 1, display: 'flex', alignItems: 'center' }}>
                <div style={{ width: '1px', height: '14px', backgroundColor: 'var(--border-medium)', marginRight: isPositive ? '0' : '3px' }} />

                {isPositive ? (
                  <div style={{ width: `${width}%`, height: '14px', backgroundColor: color, borderRadius: '0 2px 2px 0' }} />
                ) : (
                  <div style={{ flex: 1, display: 'flex', justifyContent: 'flex-end' }}>
                    <div style={{ width: `${width}%`, height: '14px', backgroundColor: color, borderRadius: '2px 0 0 2px' }} />
                  </div>
                )}

                {!isPositive && <div style={{ width: '1px', height: '14px', backgroundColor: 'var(--border-medium)', marginLeft: '3px' }} />}

                <div style={{ paddingLeft: '8px', color: 'var(--text-muted)', fontFamily: 'var(--font-body)', width: '55px', fontSize: '12px' }}>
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

export const ExplainabilityPanel = React.memo(ExplainabilityPanelInner);
