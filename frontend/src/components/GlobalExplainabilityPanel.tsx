import React from 'react';
import { ShapGlobalRow } from '../data/types';

const EXCLUDED_FEATURES = new Set(["SampleInLap", "Distance", "X", "Y"]);

function isExcludedFeature(name: string): boolean {
  if (EXCLUDED_FEATURES.has(name)) return true;
  if (name.startsWith("GP_")) return true;
  return false;
}

interface GlobalExplainabilityPanelProps {
  shapGlobal: ShapGlobalRow[];
}

const GlobalExplainabilityPanelInner: React.FC<GlobalExplainabilityPanelProps> = ({
  shapGlobal,
}) => {
  const filtered = shapGlobal.filter(s => !isExcludedFeature(s.feature));

  if (!filtered || filtered.length === 0) {
    return (
      <div style={{ padding: 'var(--spacing-md) 0', textAlign: 'center' }}>
        <div className="kicker" style={{ marginBottom: '4px' }}>Global Explainability</div>
        <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
          SHAP global values not generated. Run Phase 7 (explainability).
        </div>
      </div>
    );
  }

  const top10 = filtered.slice(0, 10);
  const maxAbs = Math.max(...top10.map(s => s.mean_abs_shap));

  return (
    <div>
      <div className="kicker" style={{ marginBottom: '12px' }}>Global Feature Importance (SHAP)</div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '5px' }}>
        {top10.map((s, idx) => {
          const width = maxAbs > 0 ? (s.mean_abs_shap / maxAbs) * 100 : 0;
          return (
            <div key={idx} style={{ display: 'flex', alignItems: 'center', fontSize: '12px', fontFamily: 'var(--font-body)' }}>
              <div style={{ width: '80px', textAlign: 'right', paddingRight: '10px', color: 'var(--text-muted)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                {s.feature}
              </div>
              <div style={{ flex: 1, height: '12px', backgroundColor: 'var(--bg-elevated)', borderRadius: '2px', overflow: 'hidden' }}>
                <div style={{ width: `${width}%`, height: '100%', backgroundColor: 'var(--series-predicted)', borderRadius: '2px', transition: 'width 0.3s ease' }} />
              </div>
              <div style={{ width: '50px', paddingLeft: '6px', color: 'var(--text-muted)', textAlign: 'right' }}>
                {s.mean_abs_shap.toFixed(4)}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};

export const GlobalExplainabilityPanel = React.memo(GlobalExplainabilityPanelInner);
