import { DashboardPanel } from './DashboardPanel';
import { Section, SlantButton } from './Readouts';
import { DashboardState } from '@/types/dashboard';
import { DASH, signed } from '@/lib/format';
import { link } from '@/lib/link';
import { cn } from '@/lib/utils';

interface ManualControlPanelProps {
  data: DashboardState;
  connected: boolean;
  onOverride: () => void;
  className?: string;
}

/** One channel of /control/channels, -1..1, filled from the middle. */
function CommandBar({ label, value, note }: { label: string; value: number | null; note: string }) {
  const v = value ?? 0;
  const width = Math.min(1, Math.abs(v)) * 100;
  return (
    <div className="cmd">
      <span className="cmd-label">{label}</span>
      <span className="cmd-bar" aria-hidden="true">
        <span className="cmd-track" />
        {value !== null && width > 0 && <span className="cmd-fill" style={{ width, left: v < 0 ? 100 - width : 100 }} />}
        <span className="cmd-zero" />
      </span>
      <span className={cn('cmd-value', value === null && 'missing')}>{signed(value, 2)}</span>
      <span className="cmd-note">{value === null ? '' : note}</span>
    </div>
  );
}

const tread = (v: number | null) => (v === null ? DASH : v > 0.02 ? 'fwd' : v < -0.02 ? 'rev' : 'stop');
const blade = (v: number | null) => (v === null ? DASH : v <= -0.95 ? 'stopped' : 'spinning');
const arm = (v: number | null) => (v === null ? DASH : v > 0.05 ? 'swing' : v < -0.05 ? 'back' : 'idle');

export function ManualControlPanel({ data, connected, onOverride, className }: ManualControlPanelProps) {
  const c = data.commands;
  const manual = data.override;
  return (
    <DashboardPanel tag="04" title="Control" className={className} aside={connected ? data.authorityNote : 'no link'}>
      <div className="flex h-full flex-col">
        <div className="flex gap-10">
          <div className="flex min-w-0 flex-1 flex-col gap-4">
            <Section title="Drive" note={c.hz > 0 ? undefined : 'no commands'} />
            <CommandBar label="L tread" value={c.left} note={tread(c.left)} />
            <CommandBar label="R tread" value={c.right} note={tread(c.right)} />
          </div>
          <div className="flex min-w-0 flex-1 flex-col gap-4">
            <Section title="Weapon" />
            <CommandBar label="Blade" value={c.blade} note={blade(c.blade)} />
            <CommandBar label="Arm" value={c.arm} note={arm(c.arm)} />
          </div>
        </div>

        <div className="mt-auto flex items-center justify-center gap-7">
          <SlantButton
            width={240}
            height={40}
            lean={10}
            disabled={!connected}
            onClick={() => link.send({ type: 'action', key: 'swap_btn_pressed' })}
            title="Swap which detected robot is Nemesis"
            className="text-[12px] tracking-[2.4px]"
          >
            Swap detection
          </SlantButton>
          <SlantButton
            width={400}
            height={50}
            lean={12}
            tone={manual ? 'solid' : 'red'}
            disabled={!connected}
            onClick={onOverride}
            aria-pressed={manual}
            title="Toggle between autonomous and manual (driver) control"
            className="text-[14px] tracking-[2.8px]"
          >
            {manual ? 'Manual — return to auto' : 'Override — take manual'}
          </SlantButton>
        </div>
      </div>
    </DashboardPanel>
  );
}
