import React from 'react';
import { ShapGlobalRow } from '../data/types';

const EXCLUDED_FEATURES = new Set(["SampleInLap", "Distance", "X", "Y"]);

function isExcludedFeature(name: string): boolean {
  if (EXCLUDED_FEATURES.has(name)) return true;
  // Filtrar one-hot encoded GP features (GP_Monaco, GP_Bahrain, etc.)
  if (name.startsWith("GP_")) return true;
  return false;
}

interface GlobalExplainabilityPanelProps {
  shapGlobal: ShapGlobalRow[];
}

export const GlobalExplainabilityPanel: React.FC<GlobalExplainabilityPanelProps> = ({
  shapGlobal,
}) => {
  const filtered = shapGlobal.filter(s => !isExcludedFeature(s.feature));

  if (!filtered || filtered.length === 0) {
    return (
      <div className="panel" style={{ padding: '12px var(--spacing-md)', textAlign: 'center', height: '100%', display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
        <div style={{ fontSize: '11px', textTransform: 'uppercase', letterSpacing: '0.08em', color: 'var(--text-dim)', marginBottom: '4px' }}>Global Explainability</div>
        <div style={{ fontSize: '13px', color: 'var(--text-muted)' }}>
          SHAP global values not generated. Run Phase 7 (explainability).
        </div>
      </div>
    );
  }

  const top10 = filtered.slice(0, 10);
  const maxAbs = Math.max(...top10.map(s => s.mean_abs_shap));

  return (
    <div className="panel" style={{ padding: 'var(--spacing-md)', height: '100%', display: 'flex', flexDirection: 'column' }}>
      <div style={{ fontSize: '12px', textTransform: 'uppercase', letterSpacing: '0.08em', color: 'var(--text-dim)', marginBottom: '12px' }}>
        Global Feature Importance (SHAP)
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', flex: 1, justifyContent: 'space-around' }}>
        {top10.map((s, idx) => {
          const width = maxAbs > 0 ? (s.mean_abs_shap / maxAbs) * 100 : 0;
          return (
            <div key={idx} style={{ display: 'flex', alignItems: 'center', fontSize: '11px' }}>
              <div style={{ width: '90px', textAlign: 'right', paddingRight: '10px', color: 'var(--text-muted)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                {s.feature}
              </div>
              <div style={{ flex: 1, height: '14px', backgroundColor: 'var(--bg-surface)', borderRadius: '2px', overflow: 'hidden' }}>
                <div style={{ width: `${width}%`, height: '100%', backgroundColor: 'var(--series-predicted)', borderRadius: '2px', transition: 'width 0.3s ease' }} />
              </div>
              <div style={{ width: '55px', paddingLeft: '6px', color: 'var(--text-dim)', fontFamily: 'ui-monospace, monospace', textAlign: 'right' }}>
                {s.mean_abs_shap.toFixed(4)}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
