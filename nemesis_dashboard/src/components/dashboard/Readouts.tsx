// The small pieces the panels are made of.
import { ButtonHTMLAttributes, ReactNode } from 'react';
import { cn } from '@/lib/utils';
import { DASH } from '@/lib/format';

interface StatProps {
  label: string;
  value: string;
  unit?: string;
  hint?: string;
  /** the full-width tile of the main page's calc column */
  large?: boolean;
}

export function Stat({ label, value, unit, hint, large }: StatProps) {
  const missing = value === DASH;
  // "12,000 rpm" has to stay inside a quarter of the telemetry panel
  const size = large ? undefined : value.length > 6 ? 17 : value.length > 5 ? 21 : undefined;
  return (
    <div className={cn('stat', large && 'stat-large')} title={hint}>
      <div className="stat-label">{label}</div>
      <div className={cn('stat-value', missing && 'missing')} style={size ? { fontSize: size } : undefined}>
        <span>{value}</span>
        {unit && <span className="stat-unit">{unit}</span>}
      </div>
    </div>
  );
}

// The narrow panels (calc, IMU) use a smaller row, 15px high; the IMU of the main page one between
const SMALL = {
  calc: { label: { fontSize: 12, lineHeight: '15px', letterSpacing: 1.68 }, value: { fontSize: 13, lineHeight: '15px' } },
  imu: { label: { fontSize: 11, lineHeight: '15px', letterSpacing: 1.54 }, value: { fontSize: 12, lineHeight: '15px' } },
  imuWide: { label: { fontSize: 13.75, lineHeight: '18px', letterSpacing: 1.9 }, value: { fontSize: 15, lineHeight: '18px' } },
};

export function Row({ label, value, tone, small }: { label: string; value: string; tone?: 'alarm'; small?: keyof typeof SMALL }) {
  const size = small ? SMALL[small] : undefined;
  return (
    <div className="kv">
      <span className="kv-label" style={size?.label}>{label}</span>
      <span className="kv-lead" />
      <span className={cn('kv-value', value === DASH && 'missing', tone)} style={size?.value}>{value}</span>
    </div>
  );
}

export function Section({ title, note, alarm, small }: { title: string; note?: ReactNode; alarm?: boolean; small?: boolean }) {
  return (
    <div className={cn('section-title', small && 'section-title-small')}>
      <span>{title}</span>
      {note && <span className={cn('section-note', alarm && 'alarm')}>{note}</span>}
    </div>
  );
}

export function Meter({ percent, tone }: { percent: number; tone: 'gold' | 'red' }) {
  return (
    <div className="meter">
      <div className={cn('meter-fill', tone === 'red' && 'meter-fill-red')} style={{ width: `${Math.max(0, Math.min(100, percent))}%` }} />
    </div>
  );
}

export type SlantTone = 'silver' | 'accent' | 'red' | 'solid' | 'quiet';

interface SlantProps {
  width: number;
  height: number;
  /** how far the top edge leans right, px */
  lean: number;
  tone?: SlantTone;
}

function shape({ width, height, lean }: SlantProps) {
  return (
    <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-hidden="true">
      <polygon points={`${lean},0 ${width},0 ${width - lean},${height} 0,${height}`} />
    </svg>
  );
}

// Whole class names: Tailwind drops component styles whose names it cannot find in the source
const TONE_CLASS: Record<SlantTone, string> = {
  silver: '',
  accent: 'slant-accent',
  red: 'slant-red',
  solid: 'slant-solid',
  quiet: 'slant-quiet',
};

export function SlantPill({ children, className, ...slant }: SlantProps & { children: ReactNode; className?: string }) {
  return (
    <div className={cn('slant', TONE_CLASS[slant.tone ?? 'silver'], className)} style={{ width: slant.width, height: slant.height }} role="status">
      {shape(slant)}
      <span>{children}</span>
    </div>
  );
}

export function SlantButton({
  width, height, lean, tone, children, className, style, ...button
}: SlantProps & ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button type="button" className={cn('slant', TONE_CLASS[tone ?? 'silver'], className)} style={{ width, height, ...style }} {...button}>
      {shape({ width, height, lean })}
      <span>{children}</span>
    </button>
  );
}
