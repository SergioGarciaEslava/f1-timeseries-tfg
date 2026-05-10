import React from 'react';
import { Header } from './Header';
import { Sidebar } from './Sidebar';
import { GlobalState, LapIndex } from '../data/types';

interface DashboardLayoutProps {
  globalState: GlobalState | null;
  lapsIndex: LapIndex[];
  activeLapUid: string | null;
  onSelectLap: (lapUid: string) => void;
  children: React.ReactNode;
}

export const DashboardLayout: React.FC<DashboardLayoutProps> = ({ 
  globalState, lapsIndex, activeLapUid, onSelectLap, children 
}) => {
  return (
    <div className="dashboard-shell">
      <Sidebar 
        lapsIndex={lapsIndex} 
        activeLapUid={activeLapUid} 
        onSelectLap={onSelectLap} 
      />
      <div className="dashboard-main">
        <main className="dashboard-scroll">
          <Header globalState={globalState} />
          <div style={{ flex: 1, minHeight: 0 }}>
            {children}
          </div>
        </main>
      </div>
    </div>
  );
};
