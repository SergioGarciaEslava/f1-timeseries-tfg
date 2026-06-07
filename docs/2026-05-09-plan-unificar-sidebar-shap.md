# Plan: unificar tablas del sidebar y filtrar SHAP global

## 1. Fusionar Model Performance + Model Selection en una tabla

**Archivo:** `frontend/src/components/ModelMetricsPanel.tsx`

**Cambio:** sustituir las dos tablas `<table>` por una sola que hace el join en
memoria. Se construye un array `merged` iterando `globalState.model_metrics` y
buscando el `selection_rmse_cv` y `selection_source` correspondientes en
`globalState.model_selection` por `model`.

Se elimina el bloque completo de la segunda tabla (líneas 56-91 actuales:
título "Model Selection" + `<table>`). El título del panel pasa de "Model
Performance" a "Model Metrics & Selection".

**Código nuevo** (sustituye las líneas 10-54 actuales):

```tsx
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

      {/* Optuna hyperparams: sin cambios, igual que ahora */}
      ...
    </div>
  );
};
```

---

## 2. Filtrar features posicionales del SHAP global

**Archivo:** `frontend/src/components/GlobalExplainabilityPanel.tsx`

**Cambio:** añadir una constante `EXCLUDED_FEATURES` y filtrar `shapGlobal`
antes de `slice(0, 10)`.

**Código nuevo** (solo cambian 2 líneas):

```tsx
const EXCLUDED_FEATURES = new Set(["SampleInLap", "Distance", "X", "Y"]);

export const GlobalExplainabilityPanel: React.FC<GlobalExplainabilityPanelProps> = ({
  shapGlobal,
}) => {
  if (!shapGlobal || shapGlobal.length === 0) {
    // ... empty state sin cambios ...
  }

  const filtered = shapGlobal.filter(s => !EXCLUDED_FEATURES.has(s.feature));
  const top10 = filtered.slice(0, 10);
  const maxAbs = Math.max(...top10.map(s => s.mean_abs_shap));

  // ... resto del render sin cambios (usa top10) ...
};
```

---

## 3. Layout: sin cambios adicionales

Al eliminar la segunda tabla, el `ModelMetricsPanel` se reduce ~16 líneas
visuales. El sidebar derecho respira mejor. No se mueven componentes de sitio.

Si tras probar el circuito siguiera apretado, se puede mover
`GlobalExplainabilityPanel` debajo del `TelemetryChart` (ancho completo), pero
eso queda fuera de este plan.
