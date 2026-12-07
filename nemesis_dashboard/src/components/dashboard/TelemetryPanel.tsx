import { DashboardPanel } from './DashboardPanel';
import { Section, Stat } from './Readouts';
import { DashboardState, EscGroup, EscReading } from '@/types/dashboard';
import { num } from '@/lib/format';

const GROUPS: { key: EscGroup; name: string }[] = [
  { key: 'driveL', name: 'Drive left' },
  { key: 'driveR', name: 'Drive right' },
  { key: 'arm', name: 'Arm' },
  { key: 'weapon', name: 'Weapon' },
];

function ChannelBlock({ name, d }: { name: string; d: EscReading }) {
  const note = d.silent ? `${d.silent.what} silent ${d.silent.s.toFixed(1)} s` : d.heard ? undefined : 'no feed';
  return (
    <div className="flex flex-col gap-[10px]">
      <Section
        title={name}
        note={note && <span className={d.silent ? undefined : 'missing'}>{note}</span>}
        alarm={!!d.silent}
      />
      <div className="flex gap-[6px] [&_.stat]:py-[6px] [&_.stat-label]:text-[13px] [&_.stat-label]:leading-[17px] [&_.stat-unit]:text-[13px]">
        <Stat label="Volt" value={num(d.volt, 1)} unit="V" />
        <Stat label="Curr" value={num(d.curr, 1)} unit="A" />
        <Stat label="Temp" value={num(d.temp)} unit="°C" />
        <Stat label="Speed" value={num(d.rpm)} unit="rpm" />
      </div>
    </div>
  );
}

export function TelemetryPanel({ data, className }: { data: DashboardState['telemetry']; className?: string }) {
  return (
    <DashboardPanel tag="03" title="Telemetry" aside="ESC + motor" className={className}>
      <div className="flex h-full flex-col justify-between">
        {GROUPS.map((g) => (
          <ChannelBlock key={g.key} name={g.name} d={data[g.key]} />
        ))}
      </div>
    </DashboardPanel>
  );
}
