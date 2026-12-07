// The main page: no telemetry panel, only the camera, vision and latency of
// system health, a bigger live feed, and calc as a full-height column. The
// layout before this one is at /draft; both use the same panels.
import { useCallback, useState } from 'react';
import { CalculationsPanel } from '@/components/dashboard/CalculationsPanel';
import { IMUPanel } from '@/components/dashboard/IMUPanel';
import { LiveFeedPanel } from '@/components/dashboard/LiveFeedPanel';
import { MachineConditionPanel } from '@/components/dashboard/MachineConditionPanel';
import { ManualControlPanel } from '@/components/dashboard/ManualControlPanel';
import { Stage } from '@/components/dashboard/Stage';
import { SystemHealthPanel } from '@/components/dashboard/SystemHealthPanel';
import { useDashboardData } from '@/hooks/useDashboardData';

const Dashboard = () => {
  const { data, handleOverride, isConnected } = useDashboardData();
  // Open the page as /?expand to start with the live feed filling the window.
  const [feedExpanded, setFeedExpanded] = useState(() => new URLSearchParams(window.location.search).has('expand'));
  const toggleFeedExpanded = useCallback(() => setFeedExpanded((prev) => !prev), []);

  // 3 columns: health + robot + IMU | camera + control | calc
  return (
    <Stage>
      <div className="board board-feed">
        <div className="column">
          <SystemHealthPanel data={data} connected={isConnected} compact className="h-[106px] flex-none" />
          <MachineConditionPanel parts={data.parts} narrow className="flex-1" />
          <IMUPanel data={data.imu} wide className="h-[272px] flex-none" />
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
          <ManualControlPanel data={data} connected={isConnected} onOverride={handleOverride} className="h-[236px] flex-none" />
        </div>

        <div className="column">
          <CalculationsPanel data={data} connected={isConnected} large className="flex-1" />
        </div>
      </div>
    </Stage>
  );
};

export default Dashboard;
