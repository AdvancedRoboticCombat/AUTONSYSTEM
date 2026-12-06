import { Activity, AlertTriangle } from 'lucide-react';
import { DashboardPanel } from './DashboardPanel';
import type {
  ControlTelemetry,
  HealthSummary,
  IMUData,
  SystemHealth,
} from '@/types/dashboard';

interface SystemHealthPanelProps {
  data: SystemHealth;
  health?: HealthSummary;
  imu?: IMUData;
  control?: ControlTelemetry;
  wsConnected?: boolean;
  hasLiveHomog?: boolean;
}

type NodeTone = 'ok' | 'warn' | 'idle' | 'err';

interface ReadinessItem {
  label: string;
  detail: string;
  tone: NodeTone;
}

const DOT_STYLE: Record<NodeTone, string> = {
  ok: 'bg-emerald-400',
  warn: 'bg-amber-400',
  idle: 'bg-slate-600',
  err: 'bg-red-500',
};

const TEXT_STYLE: Record<NodeTone, string> = {
  ok: 'text-emerald-300',
  warn: 'text-amber-300',
  idle: 'text-slate-500',
  err: 'text-red-400',
};

export function SystemHealthPanel({
  data,
  health,
  imu,
  control,
  wsConnected = false,
  hasLiveHomog = false,
}: SystemHealthPanelProps) {
  const v = data.vision;
  const captureFps = v.captureFps ?? 0;
  const visionFps = v.fps ?? 0;
  const latencyMs = v.latencyMs ?? 0;
  const nemConf = Math.max(0, Math.min(100, v.nemConfidence ?? 0));
  const oppConf = Math.max(0, Math.min(100, v.oppConfidence ?? 0));

  const homogLocked = hasLiveHomog || !!health?.homographyReady;
  const homogClicks = health?.homographyClicks ?? 0;
  const homogNeeded = health?.homographyNeeded || 4;
  const keepOutCount = health?.keepOutCount ?? health?.keepOut?.length ?? 0;
  const frameSizeMismatch = health?.frameSizeMismatch ?? null;

  const imuStatus = imu?.status ?? health?.imuStatus ?? 'offline';
  const ctrlStatus = control?.status ?? health?.controlStatus ?? 'offline';
  const rosConnected = !!health?.rosConnected;

  const nodes: ReadinessItem[] = [
    {
      label: 'Camera',
      detail: captureFps > 0 ? `${captureFps.toFixed(0)} fps` : 'Standby',
      tone: captureFps > 0 ? (health?.fightVideoActive ? 'warn' : 'ok') : 'idle',
    },
    {
      label: 'Vision',
      detail:
        visionFps > 0
          ? `${visionFps.toFixed(0)} fps · ${latencyMs.toFixed(0)}ms`
          : (health?.visionMethod ?? 'none').toUpperCase(),
      tone: visionFps > 0 ? 'ok' : 'idle',
    },
    {
      label: 'Homography',
      detail: frameSizeMismatch
        ? 'Size Mismatch'
        : homogLocked
          ? keepOutCount > 0
            ? `Locked · ${keepOutCount}W`
            : 'Locked'
          : homogClicks > 0
            ? `Cal ${homogClicks}/${homogNeeded}`
            : 'Uncal',
      tone: frameSizeMismatch ? 'warn' : homogLocked ? 'ok' : homogClicks > 0 ? 'warn' : 'idle',
    },
    {
      label: 'IMU Link',
      detail:
        imuStatus === 'live'
          ? `${(imu?.hz ?? 0).toFixed(0)} Hz`
          : imuStatus === 'stale'
            ? `Stale ${(imu?.ageSec ?? 0).toFixed(1)}s`
            : 'Offline',
      tone: imuStatus === 'live' ? 'ok' : imuStatus === 'stale' ? 'warn' : 'idle',
    },
    {
      label: 'ROS Bridge',
      detail: rosConnected ? 'Online' : 'No ROS',
      tone: rosConnected ? 'ok' : 'idle',
    },
    {
      label: 'Control Out',
      detail:
        ctrlStatus === 'live'
          ? `${control?.source === 'manual' ? 'RC' : 'Policy'} ${(control?.hz ?? 0).toFixed(0)}Hz`
          : ctrlStatus === 'stale'
            ? 'Failsafe'
            : !wsConnected
              ? 'No Link'
              : 'Idle',
      tone:
        ctrlStatus === 'live'
          ? control?.source === 'manual'
            ? 'warn'
            : 'ok'
          : !wsConnected
            ? 'err'
            : ctrlStatus === 'stale'
              ? 'warn'
              : 'idle',
    },
  ];

  const readyCount = nodes.filter((n) => n.tone === 'ok').length;

  return (
    <DashboardPanel
      title="System Readiness"
      icon={<Activity className="w-3.5 h-3.5 text-slate-400" />}
      aside={
        <span className="pit-num text-[10px] font-semibold text-slate-400">
          {readyCount}/{nodes.length} ACTIVE
        </span>
      }
      bodyClassName="p-2.5 flex flex-col gap-2 justify-between"
    >
      {/* 6-node subsystem matrix */}
      <div className="grid grid-cols-3 gap-1.5">
        {nodes.map((node) => (
          <div
            key={node.label}
            className="pit-well px-2 py-1.5 flex flex-col gap-0.5 min-w-0"
          >
            <div className="flex items-center gap-1.5 min-w-0">
              <span className={`w-1.5 h-1.5 rounded-full flex-shrink-0 ${DOT_STYLE[node.tone]}`} />
              <span className="pit-label !text-[9px] truncate">{node.label}</span>
            </div>
            <span className={`pit-num text-[10.5px] font-medium truncate ${TEXT_STYLE[node.tone]}`}>
              {node.detail}
            </span>
          </div>
        ))}
      </div>

      {/* Frame-size mismatch warning banner */}
      {frameSizeMismatch && (
        <div
          className="flex items-center gap-1.5 rounded-md bg-amber-950/60 border border-amber-400/45 px-2 py-1 text-[10px] text-amber-200"
          title={frameSizeMismatch.message}
        >
          <AlertTriangle className="w-3.5 h-3.5 text-amber-400 flex-shrink-0" />
          <span className="pit-num truncate">
            Frame {frameSizeMismatch.actual[0]}×{frameSizeMismatch.actual[1]} ≠ Map {frameSizeMismatch.expected[0]}×{frameSizeMismatch.expected[1]} (remap or fix ROI)
          </span>
        </div>
      )}

      {/* Real vision confidence strip */}
      <div className="grid grid-cols-2 gap-2">
        <div className="flex items-center gap-2">
          <span className="pit-label !text-[9px] text-amber-400/90 w-10">Nem</span>
          <div className="flex-1 h-1.5 rounded-full bg-[#07090E] border border-white/[0.06] overflow-hidden">
            <div
              className="h-full rounded-full bg-amber-400 transition-[width] duration-150"
              style={{ width: `${nemConf}%` }}
            />
          </div>
          <span className="pit-num text-[10px] text-slate-300 w-7 text-right">
            {nemConf > 0 ? `${nemConf.toFixed(0)}%` : '--'}
          </span>
        </div>

        <div className="flex items-center gap-2">
          <span className="pit-label !text-[9px] text-sky-400/90 w-10">Opp</span>
          <div className="flex-1 h-1.5 rounded-full bg-[#07090E] border border-white/[0.06] overflow-hidden">
            <div
              className="h-full rounded-full bg-sky-400 transition-[width] duration-150"
              style={{ width: `${oppConf}%` }}
            />
          </div>
          <span className="pit-num text-[10px] text-slate-300 w-7 text-right">
            {oppConf > 0 ? `${oppConf.toFixed(0)}%` : '--'}
          </span>
        </div>
      </div>
    </DashboardPanel>
  );
}
