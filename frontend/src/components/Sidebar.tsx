import React, { useMemo, useState } from 'react';
import { LapIndex } from '../data/types';
import { SeverityBadge } from './SeverityBadge';
import { formatNumber } from '../utils/formatters';

interface SidebarProps {
  lapsIndex: LapIndex[];
  activeLapUid: string | null;
  onSelectLap: (lapUid: string) => void;
}

const SidebarInner: React.FC<SidebarProps> = ({ lapsIndex, activeLapUid, onSelectLap }) => {
  const [filterGP, setFilterGP] = useState<string>('');

  const uniqueGPs = useMemo(
    () => Array.from(new Set(lapsIndex.map(l => l.GP))).sort(),
    [lapsIndex],
  );
  const filteredLaps = useMemo(
    () => lapsIndex.filter(lap => filterGP === '' || lap.GP === filterGP),
    [lapsIndex, filterGP],
  );

  return (
    <aside className="dashboard-sidebar" style={{
      display: 'flex',
      flexDirection: 'column',
      height: '100%',
    }}>
      <div style={{ padding: 'var(--spacing-md) var(--spacing-md) 12px', borderBottom: '1px solid var(--border-subtle)' }}>
        <div style={{
          marginBottom: '10px',
          fontFamily: 'var(--font-display)',
          fontWeight: 600,
          fontSize: '13px',
          textTransform: 'uppercase',
          letterSpacing: '0.06em',
          color: 'var(--text-muted)',
        }}>Anomalous Laps</div>
        <select
          value={filterGP}
          onChange={(e) => setFilterGP(e.target.value)}
          style={{
            width: '100%',
            padding: '8px 10px',
            backgroundColor: 'var(--bg-elevated)',
            border: '1px solid var(--border-subtle)',
            color: 'var(--text)',
            borderRadius: 'var(--radius-sm)',
            fontSize: '13px',
            fontFamily: 'var(--font-body)',
            outline: 'none',
            cursor: 'pointer',
          }}
        >
          <option value="">All Grands Prix</option>
          {uniqueGPs.map(gp => (
            <option key={gp} value={gp}>{gp}</option>
          ))}
        </select>
      </div>

      <div style={{ flex: 1, overflowY: 'auto' }}>
        <ul style={{ listStyle: 'none', margin: 0, padding: 0, display: 'flex', flexDirection: 'column' }}>
          {filteredLaps.map(lap => {
            const isActive = lap.LapUID === activeLapUid;
            const sev = lap.max_severity?.toLowerCase();
            const dotColor =
              sev === 'high' ? 'var(--severity-high)' :
              sev === 'warning' ? 'var(--severity-warning)' :
              'var(--severity-normal)';

            return (
              <li key={lap.LapUID} style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                <button
                  onClick={() => onSelectLap(lap.LapUID)}
                  style={{
                    width: '100%',
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    padding: '12px 16px 12px 14px',
                    backgroundColor: isActive ? 'rgba(255,255,255,0.08)' : 'transparent',
                    border: 'none',
                    textAlign: 'left',
                    transition: 'background-color 0.12s ease',
                    cursor: 'pointer',
                    fontFamily: 'var(--font-body)',
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                    <span
                      aria-hidden
                      style={{
                        width: '6px',
                        height: '6px',
                        borderRadius: '50%',
                        backgroundColor: dotColor,
                        flexShrink: 0,
                        boxShadow: `0 0 6px ${dotColor}`,
                      }}
                    />
                    <div>
                      <div style={{
                        fontWeight: isActive ? 600 : 500,
                        color: isActive ? 'var(--text)' : 'var(--text-muted)',
                        fontSize: '13px',
                        letterSpacing: '0.01em',
                      }}>
                        {lap.Year} {lap.GP}
                      </div>
                      <div style={{ fontSize: '12px', color: 'var(--text-muted)', marginTop: '2px' }}>
                        {lap.Driver} · Lap {lap.LapNumber}
                      </div>
                    </div>
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: '4px' }}>
                    <SeverityBadge severity={lap.max_severity} />
                    <span style={{ fontSize: '12px', fontFamily: 'var(--font-body)', color: 'var(--text-muted)' }}>
                      {formatNumber(lap.max_anomaly_score, 2)}
                    </span>
                  </div>
                </button>
              </li>
            );
          })}
        </ul>
      </div>
    </aside>
  );
};

export const Sidebar = React.memo(SidebarInner);
