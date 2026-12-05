import { useCallback, useState } from 'react';
import { CalculationsPanel } from '@/components/dashboard/CalculationsPanel';
import { IMUPanel } from '@/components/dashboard/IMUPanel';
import { LiveFeedPanel } from '@/components/dashboard/LiveFeedPanel';
import { MachineConditionPanel } from '@/components/dashboard/MachineConditionPanel';
import { ManualControlPanel } from '@/components/dashboard/ManualControlPanel';
import { Stage } from '@/components/dashboard/Stage';
import { SystemHealthPanel } from '@/components/dashboard/SystemHealthPanel';
import { TelemetryPanel } from '@/components/dashboard/TelemetryPanel';
import { useDashboardData } from '@/hooks/useDashboardData';

// /draft: the layout the main page had before, kept to compare with. It still
// has the telemetry panel and everything in system health.
const DraftDashboard = () => {
  const { data, handleOverride, isConnected } = useDashboardData();
  // Open the page as /?expand to start with the live feed filling the window.
  const [feedExpanded, setFeedExpanded] = useState(() => new URLSearchParams(window.location.search).has('expand'));
  const toggleFeedExpanded = useCallback(() => setFeedExpanded((prev) => !prev), []);

  // 3 columns: readouts | camera + control | robot
  return (
    <Stage>
      <div className="board">
        <div className="column">
          <SystemHealthPanel data={data} connected={isConnected} className="h-[372px] flex-none" />
          <TelemetryPanel data={data.telemetry} className="flex-1" />
        </div>

        <div className="column">
          {/* Expanded, the feed covers the page from inside its panel, so it keeps its picture */}
          <LiveFeedPanel
            data={data}
            connected={isConnected}
            expanded={feedExpanded}
            onToggleExpand={toggleFeedExpanded}
            className="flex-1"
          />
          <ManualControlPanel data={data} connected={isConnected} onOverride={handleOverride} className="h-[304px] flex-none" />
        </div>

        <div className="column">
          <MachineConditionPanel parts={data.parts} className="flex-1" />
          <div className="flex h-[304px] flex-none gap-2">
            <IMUPanel data={data.imu} className="w-[196px] flex-none" />
            <CalculationsPanel data={data} connected={isConnected} className="flex-1" />
          </div>
        </div>
      </div>
    </Stage>
  );
};

export default DraftDashboard;
