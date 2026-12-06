import { useCallback, useEffect, useState } from 'react';
import { ShieldAlert, ShieldCheck } from 'lucide-react';
import { LiveFeedPanel } from '@/components/dashboard/LiveFeedPanel';
import { ArenaRadarPanel } from '@/components/dashboard/ArenaRadarPanel';
import { ManualControlPanel } from '@/components/dashboard/ManualControlPanel';
import { IMUPanel } from '@/components/dashboard/IMUPanel';
import { TelemetryPanel } from '@/components/dashboard/TelemetryPanel';
import { SystemHealthPanel } from '@/components/dashboard/SystemHealthPanel';
import { useDashboardData } from '@/hooks/useDashboardData';
import { useArenaTelemetry } from '@/hooks/useArenaTelemetry';

function useClock() {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => {
    const id = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(id);
  }, []);
  return now.toLocaleTimeString('en-GB');
}

function NemesisEmblem() {
  return (
    <svg
      viewBox="0 0 28 28"
      className="w-7 h-7 flex-shrink-0"
      aria-hidden="true"
    >
      <rect
        x="1"
        y="1"
        width="26"
        height="26"
        rx="6"
        fill="#121722"
        stroke="rgba(245, 158, 11, 0.45)"
        strokeWidth="1.2"
      />
      {/* Stylized precision N + angular saw-crest */}
      <path
        d="M7.5 20.5V7.5L14 15.2L20.5 7.5V20.5"
        fill="none"
        stroke="#F8FAFC"
        strokeWidth="2.1"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <polygon points="14,5.5 16.4,9 11.6,9" fill="#F59E0B" />
    </svg>
  );
}

function LinkPill({
  label,
  value,
  dotClass,
  valueClass = 'text-slate-200',
}: {
  label: string;
  value: string;
  dotClass: string;
  valueClass?: string;
}) {
  return (
    <div className="inline-flex items-center gap-1.5 rounded-md bg-[#0E121A] border border-white/[0.07] px-2 py-1">
      <span className={`w-1.5 h-1.5 rounded-full flex-shrink-0 ${dotClass}`} />
      <span className="pit-label !text-[9.5px]">{label}</span>
      <span className={`pit-num text-[11px] font-semibold leading-none ${valueClass}`}>
        {value}
      </span>
    </div>
  );
}

const Dashboard = () => {
  const { data, handleOverride, setOverride, isConnected } = useDashboardData();
  const arena = useArenaTelemetry();
  const [feedExpanded, setFeedExpanded] = useState(
    () => new URLSearchParams(window.location.search).has('expand'),
  );
  const clock = useClock();

  const manual = !!data.override;
  const toggleFeedExpanded = useCallback(() => setFeedExpanded((prev) => !prev), []);

  // Keyboard shortcut: Shift+M toggles Manual Override safely
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.repeat || !e.shiftKey) return;
      if (e.key !== 'M' && e.key !== 'm') return;
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return;
      }
      e.preventDefault();
      handleOverride();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleOverride]);

  const captureFps = data.systemHealth.vision.captureFps ?? 0;
  const imuStatus = data.imu.status ?? (data.imu.connected ? 'live' : 'offline');
  const imuHz = data.imu.hz ?? 0;
  const rosConnected = !!data.health?.rosConnected;

  return (
    <div className="min-h-screen lg:h-screen w-full lg:overflow-hidden flex flex-col bg-[#080A0F] text-slate-100">
      {/* Edge-to-edge architectural mode indicator strip */}
      <div
        className={`w-full flex-shrink-0 transition-all duration-200 ${
          manual
            ? 'h-[3px] override-ribbon'
            : 'h-[2px] bg-gradient-to-r from-emerald-500/20 via-emerald-400/90 to-emerald-500/20'
        }`}
      />

      {/* Top Mission Control Bar */}
      <header
        className={`flex items-center justify-between gap-3 px-3.5 h-[52px] flex-shrink-0 border-b transition-colors duration-200 ${
          manual
            ? 'bg-red-950/25 border-red-500/30'
            : 'bg-[#0B0E15]/95 border-white/[0.07]'
        }`}
      >
        {/* Left: Emblem & Wordmark */}
        <div className="flex items-center gap-2.5 min-w-0">
          <NemesisEmblem />
          <div className="flex flex-col leading-none">
            <div className="flex items-center gap-2">
              <span className="font-display font-bold text-[19px] tracking-[0.22em] text-slate-100 leading-none">
                NEMESIS
              </span>
              <span className="hidden sm:inline-block px-1.5 py-0.5 rounded bg-amber-500/12 border border-amber-500/25 text-[9px] font-semibold tracking-widest uppercase text-amber-300">
                PIT-WALL
              </span>
            </div>
            <span className="hidden md:block text-[10px] text-slate-500 tracking-wider mt-0.5">
              USC ARC // COMBAT AUTONOMY TELEMETRY
            </span>
          </div>
        </div>

        {/* Center: Primary Mode Switch Pill */}
        <button
          type="button"
          onClick={handleOverride}
          role="switch"
          aria-checked={manual}
          title="Toggle between Autonomous Policy and Manual RC Override (Shift+M)"
          className={`group inline-flex items-center gap-2.5 rounded-lg px-3.5 py-1.5 border transition-all duration-150 cursor-pointer flex-shrink-0 ${
            manual
              ? 'bg-gradient-to-r from-red-600/90 to-amber-600/90 border-red-400/75 text-white shadow-[0_0_24px_-4px_rgba(239,68,68,0.65)] hover:brightness-110'
              : 'bg-emerald-500/12 border-emerald-500/40 text-emerald-200 hover:bg-emerald-500/18 hover:border-emerald-400/60'
          }`}
        >
          {manual ? (
            <ShieldAlert className="w-4 h-4 text-white animate-pulse" />
          ) : (
            <ShieldCheck className="w-4 h-4 text-emerald-400" />
          )}
          <span className="font-display font-bold text-[13px] tracking-[0.18em] uppercase leading-none">
            {manual ? 'MANUAL OVERRIDE' : 'AUTONOMOUS'}
          </span>
          <kbd
            className={`hidden sm:inline-block rounded px-1.5 py-0.5 text-[9.5px] font-mono leading-none border ${
              manual
                ? 'bg-black/25 border-white/25 text-white/90'
                : 'bg-black/30 border-emerald-400/25 text-emerald-300/80'
            }`}
          >
            SHIFT+M
          </kbd>
        </button>

        {/* Right: Compact Live Link Strip & Mission Clock */}
        <div className="flex items-center gap-1.5 flex-shrink-0">
          <LinkPill
            label="WS"
            value={isConnected ? 'UP' : 'DOWN'}
            dotClass={isConnected ? 'bg-emerald-400' : 'bg-red-500 animate-pulse'}
            valueClass={isConnected ? 'text-emerald-300' : 'text-red-400'}
          />
          <div className="hidden md:flex items-center gap-1.5">
            <LinkPill
              label="CAM"
              value={captureFps > 0 ? `${captureFps.toFixed(0)} FPS` : '--'}
              dotClass={
                captureFps > 0
                  ? data.health?.fightVideoActive
                    ? 'bg-amber-400'
                    : 'bg-emerald-400'
                  : 'bg-slate-600'
              }
              valueClass={captureFps > 0 ? 'text-slate-100' : 'text-slate-500'}
            />
            <LinkPill
              label="IMU"
              value={imuStatus === 'live' ? `${imuHz.toFixed(0)} Hz` : imuStatus === 'stale' ? 'STALE' : 'OFF'}
              dotClass={
                imuStatus === 'live'
                  ? 'bg-emerald-400'
                  : imuStatus === 'stale'
                    ? 'bg-amber-400'
                    : 'bg-slate-600'
              }
              valueClass={
                imuStatus === 'live'
                  ? 'text-emerald-300'
                  : imuStatus === 'stale'
                    ? 'text-amber-300'
                    : 'text-slate-500'
              }
            />
            <LinkPill
              label="ROS"
              value={rosConnected ? 'ON' : 'OFF'}
              dotClass={rosConnected ? 'bg-emerald-400' : 'bg-slate-600'}
              valueClass={rosConnected ? 'text-emerald-300' : 'text-slate-500'}
            />
          </div>
          <div className="hidden xl:block pl-2 ml-0.5 border-l border-white/[0.08] pit-num text-xs text-slate-300 w-[68px] text-right">
            {clock}
          </div>
        </div>
      </header>

      {/* Main 2-Column Cockpit: Left (~62%) Situational Awareness | Right (~38%) Telemetry & Control */}
      <main className="flex-1 min-h-0 p-3 grid grid-cols-1 lg:grid-cols-[minmax(0,62fr)_minmax(0,38fr)] gap-3">
        {/* Primary Viewport Column */}
        <div className="flex flex-col lg:grid lg:grid-rows-[minmax(0,1.62fr)_minmax(0,1fr)] gap-3 min-h-0">
          <div className="min-h-[300px] lg:min-h-0">
            <LiveFeedPanel
              expanded={feedExpanded}
              onToggleExpand={toggleFeedExpanded}
              systemHealth={data.systemHealth}
              health={data.health}
            />
          </div>
          <div className="min-h-[240px] lg:min-h-0">
            <ArenaRadarPanel arena={arena} imu={data.imu} health={data.health} />
          </div>
        </div>

        {/* Telemetry & Control Rail */}
        <div className="flex flex-col gap-3 min-h-0">
          <div className="flex-shrink-0">
            <ManualControlPanel
              control={data.control}
              override={manual}
              onOverride={handleOverride}
              onSetOverride={setOverride}
            />
          </div>

          <div className="flex-shrink-0">
            <IMUPanel data={data.imu} />
          </div>

          <div className="flex-1 min-h-[120px]">
            <TelemetryPanel motors={data.motors} calculations={data.calculations} />
          </div>

          <div className="flex-shrink-0">
            <SystemHealthPanel
              data={data.systemHealth}
              health={data.health}
              imu={data.imu}
              control={data.control}
              wsConnected={isConnected}
              hasLiveHomog={arena.hasHomography}
            />
          </div>
        </div>
      </main>
    </div>
  );
};

export default Dashboard;
