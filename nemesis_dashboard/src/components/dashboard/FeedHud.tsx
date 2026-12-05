// What only the full-screen feed shows: engagement geometry and the arena from above.
import { CSSProperties } from 'react';
import { Arena, Direction, Engagement } from '@/types/dashboard';
import { DASH, num, signed } from '@/lib/format';

export function EngagementHud({ data, style }: { data: Engagement; style?: CSSProperties }) {
  const bearing = data.bearingDeg === null ? DASH : `${num(data.bearingDeg)}° ${data.bearingSide}`;
  const rows: [string, string, string][] = [
    ['DIST', num(data.distanceFt, 1), 'FT'],
    ['CLOSE', signed(data.closingFtS), 'ft/s'],
    ['TTC', num(data.ttcS, 1), 's'],
    ['BRG', bearing, 'off nose'],
  ];
  return (
    <div className="hud hud-engagement" style={style} aria-label="Engagement">
      <div className="hud-title">Engagement</div>
      {rows.map(([label, value, unit]) => (
        <div className="hud-row" key={label}>
          <span>{label}</span>
          <span className={value === DASH ? 'missing' : undefined}>{value}</span>
          <small>{unit}</small>
        </div>
      ))}
    </div>
  );
}

const SIZE = 220;
const GRID_FT = 4;

/** The floor from above, turned the way the camera sees it. */
export function ArenaHud({ data, bandDir, style }: { data: Arena; bandDir: Direction | null; style?: CSSProperties }) {
  const { widthFt, heightFt } = data;
  const axes = data.axes ?? { x: [1, 0] as Direction, y: [0, -1] as Direction };

  // arena direction or centred, unit-square position -> picture direction
  const turn = (x: number, y: number) => [axes.x[0] * x + axes.y[0] * y, axes.x[1] * x + axes.y[1] * y];
  const place = (x: number, y: number) => {
    const [u, v] = turn(x / widthFt - 0.5, y / heightFt - 0.5);
    return [(u + 0.5) * SIZE, (v + 0.5) * SIZE];
  };

  const dots: number[][] = [];
  for (let x = GRID_FT; x < widthFt; x += GRID_FT) {
    for (let y = GRID_FT; y < heightFt; y += GRID_FT) dots.push(place(x, y));
  }

  const nem = data.nemesis && place(data.nemesis.x, data.nemesis.y);
  const opp = data.opponent && place(data.opponent.x, data.opponent.y);

  let wedge: string | null = null;
  if (nem && data.headingRad !== null) {
    const tip = (offset: number) => {
      const [dx, dy] = turn(Math.cos(data.headingRad! + offset), Math.sin(data.headingRad! + offset));
      return `${nem[0] + 31 * dx},${nem[1] + 31 * dy}`;
    };
    wedge = `${nem[0]},${nem[1]} ${tip(0.3)} ${tip(-0.3)}`;
  }

  let band: number[] | null = null;
  if (bandDir) {
    const [dx, dy] = turn(bandDir[0], bandDir[1]);
    band = dx !== 0
      ? [dx < 0 ? 2 : SIZE - 2, 2, dx < 0 ? 2 : SIZE - 2, SIZE - 2]
      : [2, dy < 0 ? 2 : SIZE - 2, SIZE - 2, dy < 0 ? 2 : SIZE - 2];
  }

  return (
    <div className="hud hud-arena" style={style}>
      <h3>Arena · {num(widthFt)} × {num(heightFt)} ft</h3>
      <svg width={SIZE} height={SIZE} viewBox={`0 0 ${SIZE} ${SIZE}`} className="block" role="img" aria-label="Arena map">
        <rect x="0.7" y="0.7" width={SIZE - 1.4} height={SIZE - 1.4} fill="#0b0c0e" stroke="#3a3f46" strokeWidth="1.3" />
        {dots.map(([x, y], i) => <circle key={i} cx={x} cy={y} r="1.2" fill="#3a3f46" />)}
        {band && <line x1={band[0]} y1={band[1]} x2={band[2]} y2={band[3]} stroke="#d9dce0" strokeWidth="3" />}
        {nem && opp && (
          <line x1={nem[0]} y1={nem[1]} x2={opp[0]} y2={opp[1]} stroke="rgb(217 220 224 / 0.8)" strokeWidth="1.3" strokeDasharray="4 5" />
        )}
        {wedge && <polygon points={wedge} fill="rgb(255 204 0 / 0.3)" />}
        {nem && <circle cx={nem[0]} cy={nem[1]} r="6.5" fill="#ffcc00" stroke="#0b0c0e" />}
        {opp && <circle cx={opp[0]} cy={opp[1]} r="6.5" fill="#d2352c" stroke="#0b0c0e" />}
      </svg>
    </div>
  );
}
