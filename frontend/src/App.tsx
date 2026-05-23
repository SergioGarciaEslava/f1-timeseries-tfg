import { useCallback, useEffect, useMemo, useState } from 'react';
import { fetchGlobalState, fetchLapsIndex, fetchLapDetail } from './data/dashboardData';
import { GlobalState, LapIndex, LapDetail } from './data/types';
import { DashboardLayout } from './components/DashboardLayout';
import { CircuitAnomalyMap } from './components/CircuitAnomalyMap';
import { TelemetryChart } from './components/TelemetryChart';
import { ExplainabilityPanel } from './components/ExplainabilityPanel';
import { GlobalExplainabilityPanel } from './components/GlobalExplainabilityPanel';
import { ModelMetricsPanel } from './components/ModelMetricsPanel';
import { DistanceTimelineBar } from './components/DistanceTimelineBar';
import { SelectedAnomalyPanel } from './components/SelectedAnomalyPanel';

const EMPTY_LIST: never[] = [];

function App() {
  const [globalState, setGlobalState] = useState<GlobalState | null>(null);
  const [lapsIndex, setLapsIndex] = useState<LapIndex[]>([]);
  const [activeLapUid, setActiveLapUid] = useState<string | null>(null);
  const [activeLapDetail, setActiveLapDetail] = useState<LapDetail | null>(null);
  const [selectedSample, setSelectedSample] = useState<number | null>(null);
  const [hoverSample, setHoverSample] = useState<number | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    async function loadInitialData() {
      try {
        const [gs, li] = await Promise.all([fetchGlobalState(), fetchLapsIndex()]);
        setGlobalState(gs);
        setLapsIndex(li);
        if (li.length > 0) {
          setActiveLapUid(li[0].LapUID);
        }
      } catch (err: any) {
        setError(err.message || 'Failed to load initial data');
      } finally {
        setLoading(false);
      }
    }
    loadInitialData();
  }, []);

  useEffect(() => {
    if (activeLapUid) {
      setHoverSample(null);
      fetchLapDetail(activeLapUid)
        .then(detail => {
          setActiveLapDetail(detail);
          setSelectedSample(detail.selected_anomaly?.SampleInLap ?? null);
        })
        .catch(err => {
          console.error(err);
          setActiveLapDetail(null);
        });
    }
  }, [activeLapUid]);

  const handleSelectLap = useCallback((lapUid: string) => {
    setActiveLapUid(lapUid);
  }, []);

  const handleHoverSample = useCallback((sample: number | null) => {
    setHoverSample(sample);
  }, []);

  const handleSelectSample = useCallback((sample: number | null) => {
    setSelectedSample(sample);
  }, []);

  const cursorSample = useMemo(
    () => (hoverSample !== null ? hoverSample : selectedSample),
    [hoverSample, selectedSample],
  );

  const selectedTelemetrySample = useMemo(
    () => activeLapDetail?.telemetry.find(t => t.SampleInLap === selectedSample),
    [activeLapDetail, selectedSample],
  );

  const shapLocalForPanel = useMemo(
    () => activeLapDetail?.selected_anomaly?.shap_local ?? EMPTY_LIST,
    [activeLapDetail],
  );

  const shapGlobalForPanel = useMemo(
    () => globalState?.shap_global ?? EMPTY_LIST,
    [globalState],
  );

  if (loading) return <div style={{ padding: '2rem', color: 'var(--text)', fontFamily: 'var(--font-body)' }}>Loading dashboard data...</div>;
  if (error) return <div style={{ padding: '2rem', color: 'var(--severity-high)', fontFamily: 'var(--font-body)' }}>Error: {error}</div>;

  return (
    <DashboardLayout
      globalState={globalState}
      lapsIndex={lapsIndex}
      activeLapUid={activeLapUid}
      onSelectLap={handleSelectLap}
    >
      {!activeLapDetail ? (
        <div className="flex items-center justify-center text-muted" style={{ height: '400px' }}>
          Loading lap details...
        </div>
      ) : (
        <div className="dashboard-content">
          {/* ── Circuit Map ── */}
          <section className="section" style={{ paddingTop: 0 }}>
            <div className="section-header">
              <div className="kicker">Circuit map</div>
              <div className="section-header__meta">
                {activeLapDetail.metadata.Driver} · Lap {activeLapDetail.metadata.LapNumber}
              </div>
            </div>
            <div className="circuit-map-wrap" style={{ minHeight: '420px' }}>
              <CircuitAnomalyMap
                telemetry={activeLapDetail.telemetry}
                selectedSample={selectedSample}
                hoverSample={hoverSample}
                onHoverSample={handleHoverSample}
                onSelectSample={handleSelectSample}
              />
            </div>
          </section>

          {/* ── Insight Grid: SHAP + Side Panel ── */}
          <section className="section">
            <div className="lap-insight-grid">
              <div className="flex-col gap-lg" style={{ display: 'flex', flexDirection: 'column', minWidth: 0 }}>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 'var(--spacing-lg)' }}>
                  <ExplainabilityPanel shapLocal={shapLocalForPanel} />
                  <GlobalExplainabilityPanel shapGlobal={shapGlobalForPanel} />
                </div>
              </div>

              <aside className="lap-side-panel">
                <SelectedAnomalyPanel
                  sample={selectedTelemetrySample}
                  referenceTelemetry={activeLapDetail.reference_telemetry}
                  referenceMetadata={activeLapDetail.reference_metadata}
                />
                <ModelMetricsPanel globalState={globalState!} />
              </aside>
            </div>
          </section>

          {/* ── Telemetry ── */}
          <section className="section">
            <div className="section-header">
              <div className="kicker">Telemetry, residuals &amp; anomaly score</div>
              <div className="chart-legend">
                <span><i className="legend-line legend-line--actual" />Actual</span>
                <span><i className="legend-line legend-line--reference" />Reference</span>
                <span><i className="legend-swatch legend-swatch--warning" />Warning</span>
                <span><i className="legend-swatch legend-swatch--high" />Anomaly</span>
              </div>
            </div>
            <TelemetryChart
              lapDetail={activeLapDetail}
              globalState={globalState!}
              cursorSample={cursorSample}
              selectedSample={selectedSample}
              onHoverSample={handleHoverSample}
              onSelectSample={handleSelectSample}
            />
            <DistanceTimelineBar
              telemetry={activeLapDetail.telemetry}
              selectedSample={selectedSample}
              onSelectSample={handleSelectSample}
            />
          </section>
        </div>
      )}
    </DashboardLayout>
  );
}

export default App;
