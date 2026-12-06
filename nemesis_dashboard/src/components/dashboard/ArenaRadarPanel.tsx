import { Radar } from 'lucide-react';
import { DashboardPanel } from './DashboardPanel';
import type { ArenaSnapshot } from '@/hooks/useArenaTelemetry';
import type { HealthSummary, IMUData } from '@/types/dashboard';

interface ArenaRadarPanelProps {
  arena: ArenaSnapshot;
  imu: IMUData;
  health?: HealthSummary;
}

// Authentic 48x48 BattleBox wall insets matching auton_training/saw_walls.py
// Outer floor: [0..48] x [0..48] ft
// Top band (y = 0 wall): y in [0, 4]
// Top bulge (BULGE_Y0: center 27, half 15, depth 2): x in [12, 42], y in [4, 6]
// Left bulge (BULGE_X0: center 24.5, half 13.5, depth 2.5): x in [0, 2.5], y in [11, 38]
// Right bulge (BULGE_X1: center 24.5, half 13.5, depth 3.0): x in [45, 48], y in [11, 38]
const BATTLEBOX_PERIMETER =
  'M 0 4 L 12 4 L 12 6 L 42 6 L 42 4 L 48 4 ' +
  'L 48 11 L 45 11 L 45 38 L 48 38 L 48 48 ' +
  'L 0 48 L 0 38 L 2.5 38 L 2.5 11 L 0 11 Z';

function wrapDeg(deg: number): number {
  let d = ((deg + 180) % 360 + 360) % 360 - 180;
  if (d === -180) d = 180;
  return d;
}

function clampCoord(v: number, maxVal: number): number {
  return Math.max(-1.5, Math.min(maxVal + 1.5, v));
}

function formatCoord(p: { x: number; y: number } | null): string {
  if (!p) return '--';
  return `${p.x.toFixed(1)}, ${p.y.toFixed(1)}`;
}

function buildGridTicks(limit: number, step: number): number[] {
  const ticks: number[] = [];
  for (let v = step; v < limit - 1e-6; v += step) {
    ticks.push(v);
  }
  return ticks;
}

export function ArenaRadarPanel({ arena, imu, health }: ArenaRadarPanelProps) {
  const arenaW = health?.arenaWidthFt && health.arenaWidthFt > 0 ? health.arenaWidthFt : 48;
  const arenaH = health?.arenaHeightFt && health.arenaHeightFt > 0 ? health.arenaHeightFt : 48;
  const maxDim = Math.max(arenaW, arenaH);
  const isBattleBox = Math.abs(arenaW - 48) < 0.5 && Math.abs(arenaH - 48) < 0.5;
  const gridStep = maxDim <= 16 ? 2 : maxDim <= 28 ? 4 : 8;
  const xTicks = buildGridTicks(arenaW, gridStep);
  const yTicks = buildGridTicks(arenaH, gridStep);

  const keepOut = arena.hasKeepOut ? arena.keepOut : (health?.keepOut ?? []);
  const homogReady = arena.hasHomography || !!health?.homographyReady;

  const imuLive = imu.status === 'live' && typeof imu.yawDeg === 'number';
  // Prefer live IMU yaw; fall back cleanly to velocity course angle when moving
  const headingDeg = imuLive
    ? (imu.yawDeg as number)
    : arena.nemCourseDeg;
  const headingSource = imuLive ? 'IMU' : arena.nemCourseDeg !== null ? 'VEL' : null;

  // Relative bearing to opponent if heading is known, else arena bearing
  const relBearing =
    arena.arenaBearingDeg !== null
      ? headingDeg !== null
        ? wrapDeg(arena.arenaBearingDeg - headingDeg)
        : wrapDeg(arena.arenaBearingDeg)
      : null;

  const nemP = arena.nemPos
    ? { x: clampCoord(arena.nemPos.x, arenaW), y: clampCoord(arena.nemPos.y, arenaH) }
    : null;
  const oppP = arena.oppPos
    ? { x: clampCoord(arena.oppPos.x, arenaW), y: clampCoord(arena.oppPos.y, arenaH) }
    : null;

  const arcPointsStr =
    arena.arc.length >= 2
      ? arena.arc
          .map((p) => `${clampCoord(p.x, arenaW).toFixed(2)},${clampCoord(p.y, arenaH).toFixed(2)}`)
          .join(' ')
      : null;

  const midpoint =
    nemP && oppP ? { x: (nemP.x + oppP.x) / 2, y: (nemP.y + oppP.y) / 2 } : null;

  const closing = arena.closingRateFtS;

  // Keep strokes and markers proportional when custom arena size != 48 ft
  const u = maxDim / 48;
  const pad = 3.2 * u;

  return (
    <DashboardPanel
      title="Tactical Arena Map"
      subtitle={`${arenaW.toFixed(0)} × ${arenaH.toFixed(0)} ft ${isBattleBox ? 'BattleBox' : 'Arena'}`}
      icon={<Radar className="w-3.5 h-3.5 text-amber-400" />}
      aside={
        <div className="flex items-center gap-2">
          <span className="inline-flex items-center gap-1 text-[10px] font-medium text-slate-400">
            <span className="w-2 h-2 rounded-full bg-amber-400" />
            NEM
          </span>
          <span className="inline-flex items-center gap-1 text-[10px] font-medium text-slate-400">
            <span className="w-2 h-2 rounded-full bg-sky-400" />
            OPP
          </span>
          {keepOut.length > 0 && (
            <span
              className="hidden sm:inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[9.5px] font-semibold uppercase tracking-wider pit-num bg-red-500/15 text-red-300 border border-red-500/30"
              title={`${keepOut.length} active SafetyShield keep-out zone${keepOut.length === 1 ? '' : 's'}`}
            >
              <span className="w-1.5 h-1.5 rounded-sm bg-red-400" />
              {keepOut.length} WALL{keepOut.length === 1 ? '' : 'S'}
            </span>
          )}
          <span
            className={`px-1.5 py-0.5 rounded text-[9.5px] font-semibold uppercase tracking-wider pit-num ${
              homogReady
                ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30'
                : 'bg-slate-800/80 text-slate-400 border border-white/[0.06]'
            }`}
          >
            {homogReady ? 'HOMOG OK' : 'NO HOMOG'}
          </span>
        </div>
      }
      bodyClassName="p-2.5 flex gap-3 h-full min-h-0"
    >
      {/* Left: High-DPI Arena SVG */}
      <div className="relative aspect-square h-full max-w-[52%] flex-shrink-0 pit-well p-1.5 flex items-center justify-center">
        <svg
          viewBox={`${-pad} ${-pad} ${arenaW + pad * 2} ${arenaH + pad * 2}`}
          className="w-full h-full overflow-visible"
          role="img"
          aria-label={`${arenaW} by ${arenaH} foot tactical arena minimap`}
        >
          <defs>
            <pattern
              id="wallHatch"
              width={2 * u}
              height={2 * u}
              patternUnits="userSpaceOnUse"
              patternTransform="rotate(45)"
            >
              <line x1="0" y1="0" x2="0" y2={2 * u} stroke="rgba(148,163,184,0.22)" strokeWidth={0.45 * u} />
            </pattern>
            <pattern
              id="keepOutHatch"
              width={1.6 * u}
              height={1.6 * u}
              patternUnits="userSpaceOnUse"
              patternTransform="rotate(-45)"
            >
              <line x1="0" y1="0" x2="0" y2={1.6 * u} stroke="rgba(248,113,113,0.45)" strokeWidth={0.45 * u} />
            </pattern>
            <radialGradient id="nemCone" cx="0%" cy="50%" r="100%">
              <stop offset="0%" stopColor="#F59E0B" stopOpacity="0.38" />
              <stop offset="100%" stopColor="#F59E0B" stopOpacity="0.0" />
            </radialGradient>
            <linearGradient id="arcGrad" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="#2DD4BF" stopOpacity="0.95" />
              <stop offset="100%" stopColor="#2DD4BF" stopOpacity="0.2" />
            </linearGradient>
          </defs>

          {/* Outer Arena Footprint */}
          <rect
            x="0"
            y="0"
            width={arenaW}
            height={arenaH}
            fill="#0A0E16"
            stroke="rgba(148,163,184,0.24)"
            strokeWidth={0.35 * u}
          />

          {/* Engineering Grid */}
          {xTicks.map((tick) => {
            const isMid = Math.abs(tick - arenaW / 2) < 0.01;
            return (
              <line
                key={`gx-${tick}`}
                x1={tick}
                y1={0}
                x2={tick}
                y2={arenaH}
                stroke={isMid ? 'rgba(148,163,184,0.14)' : 'rgba(148,163,184,0.065)'}
                strokeWidth={(isMid ? 0.28 : 0.2) * u}
                strokeDasharray={isMid ? `${1.2 * u} ${1.2 * u}` : undefined}
              />
            );
          })}
          {yTicks.map((tick) => {
            const isMid = Math.abs(tick - arenaH / 2) < 0.01;
            return (
              <line
                key={`gy-${tick}`}
                x1={0}
                y1={tick}
                x2={arenaW}
                y2={tick}
                stroke={isMid ? 'rgba(148,163,184,0.14)' : 'rgba(148,163,184,0.065)'}
                strokeWidth={(isMid ? 0.28 : 0.2) * u}
                strokeDasharray={isMid ? `${1.2 * u} ${1.2 * u}` : undefined}
              />
            );
          })}

          {/* Center Arena Ring */}
          <circle
            cx={arenaW / 2}
            cy={arenaH / 2}
            r={4.5 * u}
            fill="none"
            stroke="rgba(148,163,184,0.11)"
            strokeWidth={0.25 * u}
          />

          {/* BattleBox Shelf Bulges (48x48 standard arena only) */}
          {isBattleBox && (
            <>
              <g fill="url(#wallHatch)" stroke="rgba(148,163,184,0.28)" strokeWidth="0.25">
                <rect x="0" y="0" width="48" height="4" />
                <rect x="12" y="4" width="30" height="2" />
                <rect x="0" y="11" width="2.5" height="27" />
                <rect x="45" y="11" width="3" height="27" />
              </g>
              <path
                d={BATTLEBOX_PERIMETER}
                fill="none"
                stroke="rgba(226,232,240,0.42)"
                strokeWidth="0.45"
              />
            </>
          )}

          {!isBattleBox && (
            <rect
              x="0"
              y="0"
              width={arenaW}
              height={arenaH}
              fill="none"
              stroke="rgba(226,232,240,0.42)"
              strokeWidth={0.45 * u}
            />
          )}

          {/* Painted SafetyShield Keep-Out Zones (real boxes from arena_homography.json / Paint Walls) */}
          {keepOut.length > 0 && (
            <g>
              {keepOut.map((box, idx) => {
                const x0 = Math.min(box[0], box[1]);
                const x1 = Math.max(box[0], box[1]);
                const y0 = Math.min(box[2], box[3]);
                const y1 = Math.max(box[2], box[3]);
                const w = x1 - x0;
                const h = y1 - y0;
                if (w <= 0 || h <= 0) return null;
                return (
                  <g key={`ko-${idx}`}>
                    <rect
                      x={x0}
                      y={y0}
                      width={w}
                      height={h}
                      fill="rgba(239, 68, 68, 0.2)"
                    />
                    <rect
                      x={x0}
                      y={y0}
                      width={w}
                      height={h}
                      fill="url(#keepOutHatch)"
                      stroke="rgba(248, 113, 113, 0.72)"
                      strokeWidth={0.32 * u}
                    />
                  </g>
                );
              })}
            </g>
          )}

          {/* Subtle Axis Tick Labels */}
          <g fill="rgba(148,163,184,0.55)" fontSize={2.2 * u} fontFamily="monospace">
            {[0, arenaW / 2, arenaW].map((v) => (
              <text key={`lx-${v}`} x={v} y={-0.9 * u} textAnchor="middle">
                {Number.isInteger(v) ? v : v.toFixed(0)}
              </text>
            ))}
            {[0, arenaH / 2, arenaH].map((v) => (
              <text key={`ly-${v}`} x={-1.1 * u} y={v + 0.7 * u} textAnchor="end">
                {Number.isInteger(v) ? v : v.toFixed(0)}
              </text>
            ))}
          </g>

          {/* Nemesis Recent Path Trail */}
          {arena.nemTrail.length >= 2 &&
            arena.nemTrail.slice(1).map((pt, i) => {
              const prev = arena.nemTrail[i];
              const alpha = ((i + 1) / arena.nemTrail.length) * 0.55;
              return (
                <line
                  key={`nt-${i}`}
                  x1={clampCoord(prev.x, arenaW)}
                  y1={clampCoord(prev.y, arenaH)}
                  x2={clampCoord(pt.x, arenaW)}
                  y2={clampCoord(pt.y, arenaH)}
                  stroke="#F59E0B"
                  strokeOpacity={alpha}
                  strokeWidth={0.55 * u}
                  strokeLinecap="round"
                />
              );
            })}

          {/* Opponent Recent Path Trail */}
          {arena.oppTrail.length >= 2 &&
            arena.oppTrail.slice(1).map((pt, i) => {
              const prev = arena.oppTrail[i];
              const alpha = ((i + 1) / arena.oppTrail.length) * 0.5;
              return (
                <line
                  key={`ot-${i}`}
                  x1={clampCoord(prev.x, arenaW)}
                  y1={clampCoord(prev.y, arenaH)}
                  x2={clampCoord(pt.x, arenaW)}
                  y2={clampCoord(pt.y, arenaH)}
                  stroke="#38BDF8"
                  strokeOpacity={alpha}
                  strokeWidth={0.5 * u}
                  strokeLinecap="round"
                />
              );
            })}

          {/* Policy Predicted Arc */}
          {arcPointsStr && (
            <polyline
              points={arcPointsStr}
              fill="none"
              stroke="url(#arcGrad)"
              strokeWidth={0.85 * u}
              strokeDasharray={`${1.4 * u} ${0.8 * u}`}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          )}

          {/* Engagement Range Vector between Nemesis & Opponent */}
          {nemP && oppP && (
            <g>
              <line
                x1={nemP.x}
                y1={nemP.y}
                x2={oppP.x}
                y2={oppP.y}
                stroke="rgba(226, 232, 240, 0.35)"
                strokeWidth={0.35 * u}
                strokeDasharray={`${1.1 * u} ${0.9 * u}`}
              />
              {midpoint && arena.rangeFt !== null && (
                <g transform={`translate(${midpoint.x}, ${midpoint.y}) scale(${u})`}>
                  <rect
                    x="-4.6"
                    y="-1.8"
                    width="9.2"
                    height="3.4"
                    rx="1"
                    fill="rgba(8, 10, 15, 0.88)"
                    stroke="rgba(255,255,255,0.16)"
                    strokeWidth="0.22"
                  />
                  <text
                    x="0"
                    y="0.65"
                    textAnchor="middle"
                    fill="#E2E8F0"
                    fontSize="2.1"
                    fontFamily="monospace"
                    fontWeight="600"
                  >
                    {arena.rangeFt.toFixed(1)}ft
                  </text>
                </g>
              )}
            </g>
          )}

          {/* Opponent Live Marker */}
          {oppP && (
            <g transform={`translate(${oppP.x}, ${oppP.y}) scale(${u})`}>
              <circle r="2.6" fill="rgba(56, 189, 248, 0.14)" stroke="#38BDF8" strokeWidth="0.45" />
              <line x1="-3.5" y1="0" x2="-2.2" y2="0" stroke="#7DD3FC" strokeWidth="0.35" />
              <line x1="2.2" y1="0" x2="3.5" y2="0" stroke="#7DD3FC" strokeWidth="0.35" />
              <line x1="0" y1="-3.5" x2="0" y2="-2.2" stroke="#7DD3FC" strokeWidth="0.35" />
              <line x1="0" y1="2.2" x2="0" y2="3.5" stroke="#7DD3FC" strokeWidth="0.35" />
              <circle r="0.95" fill="#38BDF8" />
            </g>
          )}

          {/* Nemesis Live Marker + Heading Cone */}
          {nemP && (
            <g transform={`translate(${nemP.x}, ${nemP.y}) scale(${u})`}>
              {headingDeg !== null && (
                <g transform={`rotate(${headingDeg})`}>
                  {/* Forward tactical sensor/weapon cone */}
                  <path d="M 0 0 L 10.5 -4.2 A 11.3 11.3 0 0 1 10.5 4.2 Z" fill="url(#nemCone)" />
                  {/* Oriented robot chevron */}
                  <polygon
                    points="3.1,0 -1.9,-2.1 -0.9,0 -1.9,2.1"
                    fill="#F59E0B"
                    stroke="#FEF3C7"
                    strokeWidth="0.32"
                    strokeLinejoin="round"
                  />
                </g>
              )}
              {headingDeg === null && (
                <g>
                  <circle r="2.4" fill="rgba(245, 158, 11, 0.18)" stroke="#F59E0B" strokeWidth="0.45" />
                  <circle r="1.05" fill="#F59E0B" />
                </g>
              )}
            </g>
          )}
        </svg>

        {!homogReady && (
          <div className="pointer-events-none absolute inset-x-2 bottom-2 text-center">
            <span className="inline-block rounded bg-[#080A0F]/90 border border-white/10 px-2 py-0.5 text-[9.5px] uppercase tracking-wider text-slate-400">
              Awaiting homography lock
            </span>
          </div>
        )}
      </div>

      {/* Right: Compact Live Engagement & Kinematics Matrix */}
      <div className="flex-1 min-w-0 grid grid-cols-2 grid-rows-3 gap-2 h-full">
        {/* Range */}
        <div className="pit-well px-2.5 py-2 flex flex-col justify-between min-w-0">
          <span className="pit-label">Target Range</span>
          <div className="flex items-baseline gap-1">
            <span className="pit-num text-xl font-semibold text-slate-100 leading-none">
              {arena.rangeFt !== null ? arena.rangeFt.toFixed(1) : '--'}
            </span>
            <span className="text-[10px] text-slate-500 font-mono">ft</span>
          </div>
        </div>

        {/* Closing Rate */}
        <div className="pit-well px-2.5 py-2 flex flex-col justify-between min-w-0">
          <span className="pit-label">Closing Rate</span>
          <div className="flex items-baseline gap-1">
            <span
              className={`pit-num text-xl font-semibold leading-none ${
                closing === null
                  ? 'text-slate-500'
                  : closing > 0.4
                    ? 'text-emerald-400'
                    : closing < -0.4
                      ? 'text-amber-400'
                      : 'text-slate-200'
              }`}
            >
              {closing !== null ? `${closing >= 0 ? '+' : ''}${closing.toFixed(1)}` : '--'}
            </span>
            <span className="text-[10px] text-slate-500 font-mono">ft/s</span>
          </div>
        </div>

        {/* Nemesis Speed & Coords */}
        <div className="pit-well px-2.5 py-2 flex flex-col justify-between min-w-0 border-l-2 border-l-amber-500/70">
          <div className="flex items-center justify-between gap-1">
            <span className="pit-label text-amber-400/90">Nemesis</span>
            <span className="pit-num text-[10px] text-slate-400 truncate">
              {formatCoord(arena.nemPos)}
            </span>
          </div>
          <div className="flex items-baseline gap-1">
            <span className="pit-num text-lg font-semibold text-slate-100 leading-none">
              {arena.nemSpeedFtS !== null ? arena.nemSpeedFtS.toFixed(1) : '--'}
            </span>
            <span className="text-[10px] text-slate-500 font-mono">ft/s</span>
          </div>
        </div>

        {/* Opponent Speed & Coords */}
        <div className="pit-well px-2.5 py-2 flex flex-col justify-between min-w-0 border-l-2 border-l-sky-400/70">
          <div className="flex items-center justify-between gap-1">
            <span className="pit-label text-sky-400/90">Opponent</span>
            <span className="pit-num text-[10px] text-slate-400 truncate">
              {formatCoord(arena.oppPos)}
            </span>
          </div>
          <div className="flex items-baseline gap-1">
            <span className="pit-num text-lg font-semibold text-slate-100 leading-none">
              {arena.oppSpeedFtS !== null ? arena.oppSpeedFtS.toFixed(1) : '--'}
            </span>
            <span className="text-[10px] text-slate-500 font-mono">ft/s</span>
          </div>
        </div>

        {/* Relative Bearing */}
        <div className="pit-well px-2.5 py-2 flex flex-col justify-between min-w-0">
          <div className="flex items-center justify-between gap-1">
            <span className="pit-label">Bearing</span>
            {headingSource && (
              <span className="text-[9px] font-mono uppercase text-slate-500">
                {headingSource}
              </span>
            )}
          </div>
          <div className="flex items-baseline gap-1">
            <span className="pit-num text-lg font-semibold text-slate-100 leading-none">
              {relBearing !== null ? `${relBearing >= 0 ? '+' : ''}${relBearing.toFixed(0)}°` : '--'}
            </span>
          </div>
        </div>

        {/* Heading / Policy Arc */}
        <div className="pit-well px-2.5 py-2 flex flex-col justify-between min-w-0">
          <span className="pit-label">Heading</span>
          <div className="flex items-baseline justify-between gap-1">
            <span className="pit-num text-lg font-semibold text-slate-100 leading-none">
              {headingDeg !== null
                ? `${((headingDeg % 360) + 360) % 360 < 10 ? '0' : ''}${(((headingDeg % 360) + 360) % 360).toFixed(0)}°`
                : '--'}
            </span>
            {arena.arc.length >= 2 && (
              <span className="text-[9.5px] font-mono text-teal-400 uppercase">ARC</span>
            )}
          </div>
        </div>
      </div>
    </DashboardPanel>
  );
}
