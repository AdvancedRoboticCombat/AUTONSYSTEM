import { ShieldAlert, ShieldCheck, Sliders } from 'lucide-react';
import { DashboardPanel } from './DashboardPanel';
import type { ControlTelemetry } from '@/types/dashboard';

interface ManualControlPanelProps {
  control?: ControlTelemetry;
  override?: boolean;
  onOverride?: () => void;
  onSetOverride?: (manual: boolean) => void;
}

function clampUnit(v: number): number {
  return Math.max(-1, Math.min(1, v));
}

function BidirectionalBar({
  label,
  tag,
  value,
  active,
  positiveColor = 'bg-emerald-400',
  negativeColor = 'bg-rose-400',
}: {
  label: string;
  tag: string;
  value: number | null;
  active: boolean;
  positiveColor?: string;
  negativeColor?: string;
}) {
  const v = active && value !== null ? clampUnit(value) : null;
  const pct = v !== null ? Math.abs(v) * 50 : 0;
  const isPos = v !== null && v >= 0;

  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <span className="pit-num text-[9.5px] px-1 py-0.5 rounded bg-white/[0.04] text-slate-400 border border-white/[0.06]">
            {tag}
          </span>
          <span className="text-[11px] font-medium text-slate-300">{label}</span>
        </div>
        <span
          className={`pit-num text-xs font-semibold ${
            v === null
              ? 'text-slate-600'
              : Math.abs(v) < 0.02
                ? 'text-slate-400'
                : isPos
                  ? 'text-slate-100'
                  : 'text-amber-300'
          }`}
        >
          {v !== null ? `${v >= 0 ? '+' : ''}${(v * 100).toFixed(0)}%` : '--'}
        </span>
      </div>
      <div className="relative h-2 rounded-full bg-[#07090E] border border-white/[0.06] overflow-hidden">
        {/* Quarter reference ticks */}
        <span className="absolute left-1/4 top-0 bottom-0 w-px bg-white/[0.05]" />
        <span className="absolute left-3/4 top-0 bottom-0 w-px bg-white/[0.05]" />
        {/* Center zero tick */}
        <span className="absolute left-1/2 top-0 bottom-0 w-px bg-white/25 z-10" />
        {/* Bidirectional fill */}
        {v !== null && pct > 0.3 && (
          <div
            className={`absolute top-0 bottom-0 rounded-full transition-[width,left] duration-75 ${
              isPos ? positiveColor : negativeColor
            }`}
            style={{
              left: isPos ? '50%' : `${50 - pct}%`,
              width: `${pct}%`,
            }}
          />
        )}
      </div>
    </div>
  );
}

export function ManualControlPanel({
  control,
  override = false,
  onOverride,
  onSetOverride,
}: ManualControlPanelProps) {
  const status = control?.status ?? 'offline';
  const live = status === 'live';
  const stale = status === 'stale';
  const hz = control?.hz ?? 0;

  const setManual = (nextManual: boolean) => {
    if (onSetOverride) {
      onSetOverride(nextManual);
    } else if (onOverride && nextManual !== override) {
      onOverride();
    }
  };

  // Blade convention: -1.0 = stopped, > -0.5 = spinning (maps [-1..1] -> [0..100%])
  const bladeVal = live && control?.blade !== null && control?.blade !== undefined ? clampUnit(control.blade) : null;
  const bladePct = bladeVal !== null ? ((bladeVal + 1) / 2) * 100 : 0;
  const bladeSpinning = bladeVal !== null && bladeVal > -0.5;

  const armVal = live && control?.arm !== null && control?.arm !== undefined ? clampUnit(control.arm) : null;
  const armState =
    armVal === null
      ? 'OFFLINE'
      : armVal > 0.2
        ? 'FIRE'
        : armVal < -0.2
          ? 'RETRACT'
          : 'HOLD';

  return (
    <DashboardPanel
      title="Override & Drive Bus"
      icon={<Sliders className="w-3.5 h-3.5 text-slate-400" />}
      accent={override ? 'crimson' : 'emerald'}
      aside={
        <div className="flex items-center gap-1.5">
          <span
            className={`w-1.5 h-1.5 rounded-full ${
              live
                ? 'bg-emerald-400 animate-pulse'
                : stale
                  ? 'bg-amber-400'
                  : 'bg-slate-600'
            }`}
          />
          <span
            className={`pit-num text-[10px] font-semibold uppercase tracking-wider ${
              live ? 'text-emerald-300' : stale ? 'text-amber-300' : 'text-slate-500'
            }`}
          >
            {live
              ? `${control?.source === 'manual' ? 'RC' : 'POLICY'} · ${hz.toFixed(0)} Hz`
              : stale
                ? `STALE ${(control?.ageSec ?? 0).toFixed(1)}s`
                : 'BUS IDLE'}
          </span>
        </div>
      }
      bodyClassName="p-3 flex flex-col gap-2.5 justify-between"
    >
      {/* Tactile Safety Override Switch */}
      <div
        className={`rounded-lg p-1 grid grid-cols-2 gap-1 border transition-colors ${
          override
            ? 'bg-red-950/35 border-red-500/40'
            : 'bg-[#090C12] border-white/[0.07]'
        }`}
        role="group"
        aria-label="Drive authority switch"
      >
        <button
          type="button"
          onClick={() => setManual(false)}
          aria-pressed={!override}
          className={`flex items-center justify-center gap-1.5 rounded-md py-2 px-2.5 text-xs font-semibold tracking-wider uppercase transition-all cursor-pointer ${
            !override
              ? 'bg-emerald-500/18 text-emerald-200 border border-emerald-500/50 shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]'
              : 'text-slate-400 hover:text-slate-200 hover:bg-white/[0.04] border border-transparent'
          }`}
          title="Hand control to autonomous policy engine (Shift+M)"
        >
          <ShieldCheck className={`w-3.5 h-3.5 ${!override ? 'text-emerald-400' : 'text-slate-500'}`} />
          <span>Autonomous</span>
        </button>

        <button
          type="button"
          onClick={() => setManual(true)}
          aria-pressed={override}
          className={`flex items-center justify-center gap-1.5 rounded-md py-2 px-2.5 text-xs font-semibold tracking-wider uppercase transition-all cursor-pointer ${
            override
              ? 'bg-gradient-to-r from-red-600/90 to-amber-600/90 text-white border border-red-400/70 shadow-[0_0_20px_-4px_rgba(239,68,68,0.65)]'
              : 'text-slate-300 hover:text-red-200 hover:bg-red-500/10 border border-red-500/20'
          }`}
          title="Engage manual RC driver override (Shift+M)"
        >
          <ShieldAlert className={`w-3.5 h-3.5 ${override ? 'text-white' : 'text-red-400'}`} />
          <span>Manual Override</span>
        </button>
      </div>

      {/* Live /control/channels Bidirectional Tread Output */}
      <div className="pit-well px-2.5 py-2 flex flex-col gap-2">
        <BidirectionalBar
          label="Left Tread"
          tag="CH1"
          value={control?.left ?? null}
          active={live}
          positiveColor={override ? 'bg-amber-400' : 'bg-emerald-400'}
          negativeColor="bg-rose-400"
        />
        <BidirectionalBar
          label="Right Tread"
          tag="CH2"
          value={control?.right ?? null}
          active={live}
          positiveColor={override ? 'bg-amber-400' : 'bg-emerald-400'}
          negativeColor="bg-rose-400"
        />
      </div>

      {/* Weapon Blade & Hammer-Saw Arm Channels */}
      <div className="grid grid-cols-2 gap-2">
        <div className="pit-well px-2.5 py-1.5 flex flex-col gap-1">
          <div className="flex items-center justify-between gap-1">
            <span className="pit-label">CH3 Blade</span>
            <span
              className={`pit-num text-[10px] font-semibold uppercase ${
                bladeVal === null
                  ? 'text-slate-600'
                  : bladeSpinning
                    ? 'text-amber-300'
                    : 'text-slate-400'
              }`}
            >
              {bladeVal === null ? '--' : bladeSpinning ? `${bladePct.toFixed(0)}%` : 'SAFE'}
            </span>
          </div>
          <div className="h-1.5 rounded-full bg-[#07090E] border border-white/[0.06] overflow-hidden">
            <div
              className={`h-full rounded-full transition-[width] duration-75 ${
                bladeSpinning ? 'bg-amber-400' : 'bg-slate-600'
              }`}
              style={{ width: bladeVal !== null ? `${bladePct}%` : '0%' }}
            />
          </div>
        </div>

        <div className="pit-well px-2.5 py-1.5 flex flex-col gap-1">
          <div className="flex items-center justify-between gap-1">
            <span className="pit-label">CH4 Arm</span>
            <span
              className={`pit-num text-[10px] font-semibold uppercase ${
                armVal === null
                  ? 'text-slate-600'
                  : armState === 'FIRE'
                    ? 'text-amber-300'
                    : armState === 'RETRACT'
                      ? 'text-sky-300'
                      : 'text-slate-400'
              }`}
            >
              {armVal === null ? '--' : armState}
            </span>
          </div>
          <div className="relative h-1.5 rounded-full bg-[#07090E] border border-white/[0.06] overflow-hidden">
            <span className="absolute left-1/2 top-0 bottom-0 w-px bg-white/25 z-10" />
            {armVal !== null && Math.abs(armVal) > 0.02 && (
              <div
                className={`absolute top-0 bottom-0 rounded-full transition-[width,left] duration-75 ${
                  armVal > 0 ? 'bg-amber-400' : 'bg-sky-400'
                }`}
                style={{
                  left: armVal >= 0 ? '50%' : `${50 - Math.abs(armVal) * 50}%`,
                  width: `${Math.abs(armVal) * 50}%`,
                }}
              />
            )}
          </div>
        </div>
      </div>
    </DashboardPanel>
  );
}
