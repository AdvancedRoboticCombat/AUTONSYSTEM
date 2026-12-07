import { Fragment } from 'react';
import { DashboardPanel } from './DashboardPanel';
import { Row, Section, Stat } from './Readouts';
import { DashboardState } from '@/types/dashboard';
import { DASH, minutes, num, signed } from '@/lib/format';
import { cn } from '@/lib/utils';

const kj = (joules: number | null) => num(joules === null ? null : joules / 1000, 1);

/** value is the dash when unknown; the unit is written after it */
interface Reading {
  label: string;
  value: string;
  unit?: string;
}

interface CalculationsPanelProps {
  data: DashboardState;
  connected: boolean;
  /** a tile per reading, for a full-height column (the main page) */
  large?: boolean;
  className?: string;
}

export function CalculationsPanel({ data, connected, large, className }: CalculationsPanelProps) {
  const { engagement: e, kinematics: k, fight: f, weapon: w, floorMap } = data;
  const swingsKnown = f.swingsLeft !== null && f.swingsTotal !== null;
  const groups: { title: string; readings: Reading[] }[] = [
    {
      title: 'Kinematics',
      readings: [
        { label: 'Distance', value: num(e.distanceFt, 1), unit: 'ft' },
        { label: 'Closing', value: signed(e.closingFtS), unit: 'ft/s' },
        { label: 'Nem speed', value: num(k.nemSpeedFtS, 1), unit: 'ft/s' },
        { label: 'Opp speed', value: num(k.oppSpeedFtS, 1), unit: 'ft/s' },
        { label: 'Wall', value: num(k.wallFt, 1), unit: k.wallSide ? `ft ${k.wallSide}` : 'ft' },
      ],
    },
    {
      title: 'Fight',
      readings: [
        { label: 'Clock', value: minutes(f.clockS) },
        {
          label: 'Swings',
          value: swingsKnown ? `${f.swingsLeft}` : DASH,
          unit: swingsKnown ? `/ ${f.swingsTotal}${f.weaponEnabled === false ? ' · off' : ''}` : undefined,
        },
      ],
    },
    {
      title: 'Weapon',
      readings: [
        { label: 'Energy', value: kj(w.energyJ), unit: 'kJ' },
        { label: 'Transfer', value: kj(w.transferJ), unit: 'kJ' },
      ],
    },
  ];
  return (
    <DashboardPanel
      tag="07"
      title="Calc"
      className={className}
      aside={!connected || floorMap ? 'Derived' : <span className="alarm">No floor map</span>}
    >
      <div className={cn('flex flex-col', large ? 'gap-[10px]' : 'gap-[5px]')}>
        {groups.map((group, i) => (
          <Fragment key={group.title}>
            {i > 0 && <div className={cn('flex-none', large ? 'h-[14px]' : 'h-1')} />}
            <Section small title={group.title} />
            {group.readings.map(({ label, value, unit }) =>
              large ? (
                <Stat key={label} large label={label} value={value} unit={unit} />
              ) : (
                <Row key={label} small="calc" label={label} value={value === DASH || !unit ? value : `${value} ${unit}`} />
              ),
            )}
          </Fragment>
        ))}
      </div>
    </DashboardPanel>
  );
}
