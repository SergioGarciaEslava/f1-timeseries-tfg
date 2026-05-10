import React, { useState } from 'react';
import { LapIndex } from '../data/types';
import { SeverityBadge } from './SeverityBadge';
import { formatNumber } from '../utils/formatters';

interface SidebarProps {
  lapsIndex: LapIndex[];
  activeLapUid: string | null;
  onSelectLap: (lapUid: string) => void;
}

export const Sidebar: React.FC<SidebarProps> = ({ lapsIndex, activeLapUid, onSelectLap }) => {
  const [filterGP, setFilterGP] = useState<string>('');

  const uniqueGPs = Array.from(new Set(lapsIndex.map(l => l.GP))).sort();
  
  const filteredLaps = lapsIndex.filter(lap => filterGP === '' || lap.GP === filterGP);

  return (
    <aside className="dashboard-sidebar" style={{ 
      width: '320px', 
      borderRight: '1px solid var(--border)', 
      display: 'flex', 
      flexDirection: 'column',
      height: '100%',
      backgroundColor: 'var(--surface-2)'
    }}>
      <div style={{ padding: 'var(--spacing-md)', borderBottom: '1px solid var(--border)' }}>
        <div style={{ marginBottom: '12px', fontWeight: 500, fontSize: '14px', textTransform: 'uppercase', letterSpacing: '0.05em', color: 'var(--text-dim)' }}>Anomalous Laps</div>
        <select 
          value={filterGP} 
          onChange={(e) => setFilterGP(e.target.value)}
          style={{
            width: '100%',
            padding: '10px 12px',
            backgroundColor: 'var(--surface)',
            border: '1px solid var(--border)',
            color: 'var(--text)',
            borderRadius: 'var(--radius-sm)',
            fontSize: '15px',
            outline: 'none',
            cursor: 'pointer'
          }}
        >
          <option value="">All Grands Prix</option>
          {uniqueGPs.map(gp => (
            <option key={gp} value={gp}>{gp}</option>
          ))}
        </select>
      </div>

      <div style={{ flex: 1, overflowY: 'auto', padding: 'var(--spacing-xs)' }}>
        <ul style={{ listStyle: 'none', margin: 0, padding: 0, display: 'flex', flexDirection: 'column' }}>
          {filteredLaps.map(lap => {
            const isActive = lap.LapUID === activeLapUid;
            const sev = lap.max_severity?.toLowerCase();
            const sevColor =
              sev === 'high'
                ? 'var(--severity-high)'
                : sev === 'warning'
                ? 'var(--severity-warning)'
                : 'var(--severity-normal)';
            return (
              <li key={lap.LapUID}>
                <button
                  onClick={() => onSelectLap(lap.LapUID)}
                  style={{
                    width: '100%',
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    padding: '14px 16px 14px 19px',
                    backgroundColor: isActive ? 'var(--surface-3)' : 'transparent',
                    border: '1px solid transparent',
                    borderRadius: '0',
                    textAlign: 'left',
                    transition: 'background-color 0.15s ease',
                    position: 'relative',
                    cursor: 'pointer',
                  }}
                >
                  <span
                    aria-hidden
                    style={{
                      position: 'absolute',
                      left: 0,
                      top: 0,
                      bottom: 0,
                      width: '3px',
                      backgroundColor: sevColor,
                      opacity: isActive ? 1 : 0.35,
                    }}
                  />

                  <div>
                    <div style={{ fontWeight: isActive ? 600 : 500, color: isActive ? 'var(--text)' : 'var(--text-muted)', fontSize: '15px' }}>
                      {lap.Year} {lap.GP}
                    </div>
                    <div style={{ fontSize: '13px', color: 'var(--text-dim)', marginTop: '4px' }}>
                      {lap.Driver} • Lap {lap.LapNumber}
                    </div>
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: '6px' }}>
                    <SeverityBadge severity={lap.max_severity} />
                    <span style={{ fontSize: '13px', fontFamily: 'monospace', color: isActive ? 'var(--text-muted)' : 'var(--text-dim)' }}>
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
