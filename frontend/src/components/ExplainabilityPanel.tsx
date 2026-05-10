import React from 'react';
import { ShapLocal } from '../data/types';
import { formatNumber } from '../utils/formatters';

interface ExplainabilityPanelProps {
  shapLocal: ShapLocal[];
}

export const ExplainabilityPanel: React.FC<ExplainabilityPanelProps> = ({ shapLocal }) => {
  if (!shapLocal || shapLocal.length === 0) {
    return (
      <div className="panel" style={{ padding: '12px var(--spacing-md)', textAlign: 'center', height: '100%', display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
        <div style={{ fontSize: '11px', textTransform: 'uppercase', letterSpacing: '0.08em', color: 'var(--text-dim)', marginBottom: '4px' }}>Explainability</div>
        <div style={{ fontSize: '13px', color: 'var(--text-muted)' }}>
          SHAP values not generated for this model run.
        </div>
      </div>
    );
  }

  // Max width for bars
  const maxAbsShap = Math.max(...shapLocal.map(s => Math.abs(s.shap_value)));

  return (
    <div className="panel" style={{ padding: 'var(--spacing-md)', height: '100%', display: 'flex', flexDirection: 'column' }}>
      <div style={{ fontSize: '12px', textTransform: 'uppercase', letterSpacing: '0.08em', color: 'var(--text-dim)', marginBottom: '12px' }}>
        Feature Contributions (SHAP)
      </div>
      
      <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', flex: 1, justifyContent: 'space-around' }}>
        {shapLocal.map((s, idx) => {
          const isPositive = s.shap_value >= 0;
          const width = maxAbsShap > 0 ? (Math.abs(s.shap_value) / maxAbsShap) * 100 : 0;
          const color = isPositive ? 'var(--series-predicted)' : 'var(--info-soft)';
          
          return (
            <div key={idx} style={{ display: 'flex', alignItems: 'center', fontSize: '12px' }}>
              <div style={{ width: '100px', textAlign: 'right', paddingRight: '12px', color: 'var(--text-muted)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                {s.feature}
              </div>
              <div style={{ flex: 1, display: 'flex', alignItems: 'center' }}>
                {/* Center line */}
                <div style={{ width: '1px', height: '16px', backgroundColor: 'var(--border-strong)', marginRight: isPositive ? '0' : '4px' }}></div>
                
                {isPositive ? (
                  <div style={{ width: `${width}%`, height: '16px', backgroundColor: color, borderRadius: '0 2px 2px 0' }} />
                ) : (
                  <div style={{ flex: 1, display: 'flex', justifyContent: 'flex-end' }}>
                    <div style={{ width: `${width}%`, height: '16px', backgroundColor: color, borderRadius: '2px 0 0 2px' }} />
                  </div>
                )}
                
                {!isPositive && <div style={{ width: '1px', height: '16px', backgroundColor: 'var(--border-strong)', marginLeft: '4px' }}></div>}
                
                <div style={{ paddingLeft: '8px', color: 'var(--text-dim)', fontFamily: 'ui-monospace, monospace', width: '60px' }}>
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
