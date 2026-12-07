import { CSSProperties } from 'react';
import { DashboardPanel } from './DashboardPanel';
import { PartKey, PartStatus } from '@/types/dashboard';
import { cn } from '@/lib/utils';

import wordmark from './assets/nemesis-wordmark.svg';
import defaultDiagram from './assets/base.png';
import weaponMotorAlert from './assets/motor-weapon.png';
import weaponESCAlert from './assets/vesc-1.png';
import armMotorAlert from './assets/motor-arm.png';
import armESCAlert from './assets/vesc-4.png';
import leftWheelMotorAlert from './assets/motor-left.png';
import leftWheelESCAlert from './assets/vesc-2.png';
import rightWheelMotorAlert from './assets/motor-right.png';
import rightWheelESCAlert from './assets/vesc-3.png';

// Each alert is a full-size overlay of the same drawing with one part lit
const OVERLAYS: { key: PartKey; src: string; name: string }[] = [
  { key: 'weapon_motor', src: weaponMotorAlert, name: 'Weapon motor' },
  { key: 'weapon_esc', src: weaponESCAlert, name: 'Weapon ESC' },
  { key: 'arm_motor', src: armMotorAlert, name: 'Arm motor' },
  { key: 'arm_esc', src: armESCAlert, name: 'Arm ESC' },
  { key: 'leftWheel_motor', src: leftWheelMotorAlert, name: 'Left motor' },
  { key: 'leftWheel_esc', src: leftWheelESCAlert, name: 'Left ESC' },
  { key: 'rightWheel_motor', src: rightWheelMotorAlert, name: 'Right motor' },
  { key: 'rightWheel_esc', src: rightWheelESCAlert, name: 'Right ESC' },
];

// Whole class names: Tailwind drops component styles whose names it cannot find in the source
const STATUS: Record<PartStatus, { text: string; className: string }> = {
  ok: { text: 'reporting', className: 'part part-ok' },
  silent: { text: 'silent', className: 'part part-silent' },
  none: { text: 'never reported', className: 'part part-none' },
};

/** The NEMESIS logo in red with a cyan and a pink copy offset behind it. */
function Wordmark() {
  return (
    <h2 className="wordmark" aria-label="Nemesis" style={{ '--mark': `url("${wordmark}")` } as CSSProperties}>
      <i />
      <i />
      <b>
        <i />
      </b>
    </h2>
  );
}

interface MachineConditionPanelProps {
  parts: Record<PartKey, PartStatus>;
  /** legend columns as wide as their names, for the 420px column of the main page */
  narrow?: boolean;
  className?: string;
}

export function MachineConditionPanel({ parts, narrow, className }: MachineConditionPanelProps) {
  const reporting = OVERLAYS.filter((o) => parts[o.key] === 'ok').length;
  const silent = OVERLAYS.filter((o) => parts[o.key] === 'silent');
  return (
    <DashboardPanel
      tag="05"
      title="Nemesis"
      mark={<Wordmark />}
      className={className}
      aside={`${reporting} / ${OVERLAYS.length} reporting`}
    >
      <div className="flex h-full flex-col gap-4">
        <div className="relative min-h-0 flex-1">
          <img src={defaultDiagram} alt="Robot diagram" className="robot-base absolute inset-0 h-full w-full object-contain" />
          {silent.map((o) => (
            <img
              key={o.key}
              src={o.src}
              alt={`${o.name} silent`}
              className="robot-alert pointer-events-none absolute inset-0 h-full w-full object-contain"
            />
          ))}
        </div>
        <ul
          className={cn(
            'm-0 grid flex-none gap-x-2 gap-y-[6px] p-0',
            narrow ? 'grid-cols-[repeat(4,max-content)] justify-between [&_.part]:w-auto' : 'grid-cols-4',
          )}
        >
          {OVERLAYS.map((o) => (
            <li key={o.key} className={STATUS[parts[o.key]].className} title={STATUS[parts[o.key]].text}>
              {o.name}
            </li>
          ))}
        </ul>
      </div>
    </DashboardPanel>
  );
}
