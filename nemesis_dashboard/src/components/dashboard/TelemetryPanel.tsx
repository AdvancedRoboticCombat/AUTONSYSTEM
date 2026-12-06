import { Cpu, Zap } from 'lucide-react';
import { DashboardPanel } from './DashboardPanel';
import type { Calculations, MotorsTelemetry } from '@/types/dashboard';

interface TelemetryPanelProps {
  motors?: MotorsTelemetry;
  calculations?: Calculations;
}

const ERPM_SCALE = 25000;

export function TelemetryPanel({ motors, calculations }: TelemetryPanelProps) {
  const status = motors?.status ?? 'offline';
  const items = motors?.items ?? [];
  const hz = motors?.hz ?? 0;
  const hasMotors = items.length > 0 && status !== 'offline';
  const dynamicScale = Math.max(
    ERPM_SCALE,
    ...items.map((m) => Math.abs(m.erpm)),
  );
  const weaponKe = calculations?.weapon?.kineticEnergy ?? 0;

  const badgeTone =
    status === 'live' && hasMotors
      ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30'
      : status === 'stale'
        ? 'bg-amber-500/15 text-amber-300 border-amber-500/35'
        : 'bg-slate-800/80 text-slate-400 border-white/[0.06]';

  const badgeLabel =
    status === 'live' && hasMotors
      ? `${items.length} VESC · ${hz.toFixed(0)} Hz`
      : status === 'no_can'
        ? 'NO CAN DATA'
        : status === 'stale'
          ? `STALE ${(motors?.ageSec ?? 0).toFixed(1)}s`
          : 'NO CAN DATA';

  return (
    <DashboardPanel
      title="VESC Drivetrain"
      subtitle="/nemesis/motor_erpm"
      icon={<Cpu className="w-3.5 h-3.5 text-slate-400" />}
      aside={
        <div className="flex items-center gap-1.5">
          {weaponKe > 1 && (
            <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-amber-500/12 border border-amber-500/30 text-[9.5px] font-semibold pit-num text-amber-300">
              <Zap className="w-2.5 h-2.5" />
              {(weaponKe / 1000).toFixed(1)} kJ
            </span>
          )}
          <span
            className={`px-1.5 py-0.5 rounded text-[9.5px] font-semibold uppercase tracking-wider pit-num border ${badgeTone}`}
          >
            {badgeLabel}
          </span>
        </div>
      }
      bodyClassName="p-2.5 flex flex-col justify-center min-h-0"
    >
      {hasMotors ? (
        <div className="grid grid-cols-2 gap-2 h-full content-center">
          {items.map((motor) => {
            const erpm = motor.erpm;
            const pct = Math.min(50, (Math.abs(erpm) / dynamicScale) * 50);
            const dir = Math.abs(erpm) < 50 ? 'IDLE' : erpm > 0 ? 'FWD' : 'REV';

            return (
              <div key={motor.canId} className="pit-well px-2.5 py-2 flex flex-col gap-1.5">
                <div className="flex items-center justify-between gap-1">
                  <span className="pit-num text-[10px] font-semibold text-slate-300">
                    CAN #{String(motor.canId).padStart(2, '0')}
                  </span>
                  <span
                    className={`pit-num text-[9.5px] font-semibold uppercase ${
                      dir === 'FWD'
                        ? 'text-emerald-400'
                        : dir === 'REV'
                          ? 'text-rose-400'
                          : 'text-slate-500'
                    }`}
                  >
                    {dir}
                  </span>
                </div>

                <div className="flex items-baseline justify-between gap-1">
                  <span className="pit-num text-base font-semibold text-slate-100 leading-none">
                    {erpm >= 0 ? `+${erpm.toLocaleString()}` : erpm.toLocaleString()}
                  </span>
                  <span className="text-[9.5px] font-mono text-slate-500">ERPM</span>
                </div>

                <div className="relative h-1.5 rounded-full bg-[#07090E] border border-white/[0.06] overflow-hidden">
                  <span className="absolute left-1/2 top-0 bottom-0 w-px bg-white/20 z-10" />
                  {pct > 0.5 && (
                    <div
                      className={`absolute top-0 bottom-0 rounded-full transition-[width,left] duration-75 ${
                        erpm >= 0 ? 'bg-amber-400' : 'bg-rose-400'
                      }`}
                      style={{
                        left: erpm >= 0 ? '50%' : `${50 - pct}%`,
                        width: `${pct}%`,
                      }}
                    />
                  )}
                </div>
              </div>
            );
          })}
        </div>
      ) : (
        <div className="pit-well px-3 py-2.5 flex flex-col gap-2">
          <div className="grid grid-cols-4 gap-1.5">
            {[1, 2, 3, 4].map((slot) => (
              <div
                key={slot}
                className="rounded border border-dashed border-white/[0.08] bg-white/[0.015] px-2 py-1.5 flex flex-col items-center justify-center gap-0.5"
              >
                <span className="pit-num text-[9.5px] text-slate-500">CAN {slot}</span>
                <span className="pit-num text-xs text-slate-600">--</span>
              </div>
            ))}
          </div>
          <div className="flex items-center justify-between text-[10.5px] text-slate-500">
            <span>Awaiting VESC CAN telemetry frames</span>
            <span className="pit-num text-[10px] text-slate-600">
              {status === 'no_can' ? 'LoRa link up · 0 ESCs' : 'ROS / CAN offline'}
            </span>
          </div>
        </div>
      )}
    </DashboardPanel>
  );
}
