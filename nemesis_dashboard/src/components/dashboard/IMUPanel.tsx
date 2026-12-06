import { Compass } from 'lucide-react';
import { DashboardPanel } from './DashboardPanel';
import type { IMUData } from '@/types/dashboard';

interface IMUPanelProps {
  data: IMUData;
}

const COMPASS_TICKS = Array.from({ length: 36 }, (_, i) => i * 10);

function fmtSigned(v: number | null | undefined, digits = 1): string {
  if (typeof v !== 'number' || !Number.isFinite(v)) return '--';
  return `${v >= 0 ? '+' : ''}${v.toFixed(digits)}`;
}

export function IMUPanel({ data }: IMUPanelProps) {
  const status = data.status ?? (data.connected ? 'live' : 'offline');
  const live = status === 'live';
  const stale = status === 'stale';
  const hasValues = status !== 'offline' && typeof data.yawDeg === 'number';

  const yawRaw = hasValues ? (data.yawDeg as number) : null;
  const yawNorm = yawRaw !== null ? ((yawRaw % 360) + 360) % 360 : null;
  const pitch = hasValues && typeof data.pitchDeg === 'number' ? data.pitchDeg : null;
  const roll = hasValues && typeof data.rollDeg === 'number' ? data.rollDeg : null;
  const yawRateDeg = hasValues && data.gyroDeg ? data.gyroDeg.z : null;
  const yawRateRad = hasValues && data.gyroRad ? data.gyroRad.z : null;
  const accel = hasValues && data.accel ? data.accel : null;
  const accelNorm = hasValues && typeof data.accelNorm === 'number' ? data.accelNorm : null;
  const hz = data.hz ?? 0;

  // Mini tilt dot displacement inside inner r=18 horizon ring (±45° -> ±13px)
  const tiltX = roll !== null ? Math.max(-13, Math.min(13, (roll / 45) * 13)) : 0;
  const tiltY = pitch !== null ? Math.max(-13, Math.min(13, (pitch / 45) * 13)) : 0;

  // Turn rate bar normalized to ±360 deg/s
  const ratePct =
    yawRateDeg !== null ? Math.min(50, (Math.abs(yawRateDeg) / 360) * 50) : 0;

  const badgeTone = live
    ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30'
    : stale
      ? (data.ageSec ?? 0) > 1.0
        ? 'bg-red-500/15 text-red-300 border-red-500/35'
        : 'bg-amber-500/15 text-amber-300 border-amber-500/35'
      : 'bg-slate-800/80 text-slate-400 border-white/[0.06]';

  const badgeText = live
    ? `LIVE · ${hz.toFixed(0)} Hz`
    : stale
      ? `STALE · ${(data.ageSec ?? 0).toFixed(1)}s`
      : 'OFFLINE';

  return (
    <DashboardPanel
      title="IMU Attitude"
      subtitle="/nemesis/imu"
      icon={<Compass className="w-3.5 h-3.5 text-amber-400" />}
      aside={
        <span
          className={`px-1.5 py-0.5 rounded text-[9.5px] font-semibold uppercase tracking-wider pit-num border ${badgeTone}`}
        >
          {badgeText}
        </span>
      }
      bodyClassName="p-2.5 flex items-center gap-3 min-h-0"
    >
      {/* Left: Precision SVG Heading Compass & Tilt Horizon */}
      <div className="relative w-[118px] h-[118px] flex-shrink-0 pit-well p-1.5 flex items-center justify-center">
        <svg
          viewBox="-56 -56 112 112"
          className="w-full h-full"
          role="img"
          aria-label={yawNorm !== null ? `IMU Heading ${yawNorm.toFixed(1)} degrees` : 'IMU offline'}
        >
          {/* Outer bezel rings */}
          <circle r="50" fill="#070A10" stroke="rgba(255,255,255,0.1)" strokeWidth="1" />
          <circle r="38" fill="none" stroke="rgba(148,163,184,0.14)" strokeWidth="0.7" />
          <circle r="18" fill="rgba(15, 23, 42, 0.65)" stroke="rgba(148,163,184,0.16)" strokeWidth="0.7" />

          {/* Inner horizon crosshair */}
          <line x1="-18" y1="0" x2="18" y2="0" stroke="rgba(148,163,184,0.16)" strokeWidth="0.5" />
          <line x1="0" y1="-18" x2="0" y2="18" stroke="rgba(148,163,184,0.16)" strokeWidth="0.5" />

          {/* Compass degree ticks */}
          {COMPASS_TICKS.map((deg) => {
            const major = deg % 90 === 0;
            const mid = deg % 30 === 0;
            const rIn = major ? 42 : mid ? 44.5 : 46.8;
            return (
              <line
                key={deg}
                x1="0"
                y1={-50}
                x2="0"
                y2={-rIn}
                stroke={
                  major
                    ? 'rgba(241,245,249,0.75)'
                    : mid
                      ? 'rgba(148,163,184,0.45)'
                      : 'rgba(148,163,184,0.2)'
                }
                strokeWidth={major ? 1.4 : mid ? 0.9 : 0.6}
                transform={`rotate(${deg})`}
              />
            );
          })}

          {/* Cardinal numeric degrees */}
          <g fill="rgba(148,163,184,0.75)" fontSize="6.5" fontFamily="monospace" fontWeight="600" textAnchor="middle">
            <text x="0" y="-32.5">0</text>
            <text x="33.5" y="2.2">90</text>
            <text x="0" y="37.5">180</text>
            <text x="-33" y="2.2">270</text>
          </g>

          {/* Rotating heading indicator */}
          {yawNorm !== null && (
            <g transform={`rotate(${yawNorm})`} style={{ transition: 'transform 80ms linear' }}>
              <polygon points="0,-49 -4,-40 4,-40" fill="#F59E0B" />
              <line x1="0" y1="-40" x2="0" y2="-19" stroke="#F59E0B" strokeWidth="1.6" strokeLinecap="round" />
            </g>
          )}

          {/* Pitch / Roll live bubble inside center horizon */}
          {hasValues && (
            <circle
              cx={tiltX}
              cy={tiltY}
              r="3.2"
              fill={live ? '#38BDF8' : '#F59E0B'}
              fillOpacity="0.85"
              stroke="#E0F2FE"
              strokeWidth="0.7"
            />
          )}

          {/* Center readout */}
          <text
            x="0"
            y="2.6"
            textAnchor="middle"
            fill={hasValues ? '#F8FAFC' : '#475569'}
            fontSize="8.5"
            fontFamily="monospace"
            fontWeight="700"
          >
            {yawNorm !== null ? `${yawNorm.toFixed(0)}°` : '---'}
          </text>
        </svg>
      </div>

      {/* Right: 6-DOF Structured Readouts */}
      <div className="flex-1 min-w-0 flex flex-col gap-1.5">
        {/* Euler Angles */}
        <div className="grid grid-cols-3 gap-1.5">
          <div className="pit-well px-2 py-1.5">
            <div className="pit-label !text-[9px]">Yaw</div>
            <div className="pit-num text-xs font-semibold text-amber-300 mt-0.5">
              {yawNorm !== null ? `${yawNorm.toFixed(1)}°` : '--'}
            </div>
          </div>
          <div className="pit-well px-2 py-1.5">
            <div className="pit-label !text-[9px]">Pitch</div>
            <div className="pit-num text-xs font-semibold text-slate-200 mt-0.5">
              {pitch !== null ? `${fmtSigned(pitch, 1)}°` : '--'}
            </div>
          </div>
          <div className="pit-well px-2 py-1.5">
            <div className="pit-label !text-[9px]">Roll</div>
            <div className="pit-num text-xs font-semibold text-slate-200 mt-0.5">
              {roll !== null ? `${fmtSigned(roll, 1)}°` : '--'}
            </div>
          </div>
        </div>

        {/* Yaw Rate + Bidirectional Bar */}
        <div className="pit-well px-2 py-1.5 flex flex-col gap-1">
          <div className="flex items-center justify-between gap-2">
            <span className="pit-label !text-[9px]">Yaw Rate</span>
            <span className="pit-num text-[11px] font-semibold text-slate-200">
              {yawRateDeg !== null
                ? `${fmtSigned(yawRateDeg, 1)} °/s`
                : '-- °/s'}
              {yawRateRad !== null && (
                <span className="text-slate-500 font-normal ml-1.5 text-[10px]">
                  ({fmtSigned(yawRateRad, 2)} r/s)
                </span>
              )}
            </span>
          </div>
          <div className="relative h-1.5 rounded-full bg-[#07090E] border border-white/[0.06] overflow-hidden">
            <span className="absolute left-1/2 top-0 bottom-0 w-px bg-white/25 z-10" />
            {yawRateDeg !== null && ratePct > 0.5 && (
              <div
                className={`absolute top-0 bottom-0 rounded-full transition-[width,left] duration-75 ${
                  yawRateDeg >= 0 ? 'bg-amber-400' : 'bg-sky-400'
                }`}
                style={{
                  left: yawRateDeg >= 0 ? '50%' : `${50 - ratePct}%`,
                  width: `${ratePct}%`,
                }}
              />
            )}
          </div>
        </div>

        {/* Linear Acceleration */}
        <div className="pit-well px-2 py-1.5 flex items-center justify-between gap-2">
          <div className="flex flex-col">
            <span className="pit-label !text-[9px]">Lin Accel</span>
            <span className="pit-num text-[10px] text-slate-400 mt-0.5">
              {accel
                ? `X ${fmtSigned(accel.x, 1)} · Y ${fmtSigned(accel.y, 1)} · Z ${fmtSigned(accel.z, 1)}`
                : 'X -- · Y -- · Z --'}
            </span>
          </div>
          <div className="text-right flex-shrink-0">
            <div className="pit-num text-xs font-semibold text-slate-100">
              {accelNorm !== null ? `${accelNorm.toFixed(1)}` : '--'}
              <span className="text-[9.5px] text-slate-500 ml-0.5">m/s²</span>
            </div>
          </div>
        </div>
      </div>
    </DashboardPanel>
  );
}
