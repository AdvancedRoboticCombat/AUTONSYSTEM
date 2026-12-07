import { DashboardPanel } from './DashboardPanel';
import { Row } from './Readouts';
import { Imu } from '@/types/dashboard';
import { DASH, num, signed } from '@/lib/format';
import { cn } from '@/lib/utils';

const TICKS = Array.from({ length: 24 }, (_, i) => i * 15);

/** wide: the compass beside the readings instead of above them (the main page) */
export function IMUPanel({ data, wide, className }: { data: Imu; wide?: boolean; className?: string }) {
  const yaw = data.yawDeg;
  const lost = yaw === null && data.ageS !== null && data.ageS > 1;
  const link = lost ? `lost ${num(data.ageS, 1)} s` : data.hz > 0 ? `${data.hz} Hz` : DASH;
  return (
    <DashboardPanel tag="06" title="IMU" className={className}>
      <div className={cn('flex h-full items-center', wide ? 'pl-[6px]' : 'flex-col justify-center gap-[6px]')}>
        <svg
          viewBox="0 0 140 140"
          width={wide ? 200 : 140}
          height={wide ? 200 : 140}
          className="flex-none overflow-visible drop-shadow-[0_0_5px_rgba(255,204,0,0.25)]"
          role="img"
          aria-label={yaw === null ? 'No heading from the IMU' : `Heading ${yaw.toFixed(0)} degrees`}
        >
          <circle cx="70" cy="70" r="64.4" fill="none" stroke="rgb(163 169 177 / 0.5)" strokeWidth="1.4" />
          <circle cx="70" cy="70" r="42" fill="none" stroke="rgb(163 169 177 / 0.22)" strokeWidth="1.4" />
          <circle cx="70" cy="70" r="19.6" fill="none" stroke="rgb(163 169 177 / 0.14)" strokeWidth="1.4" />
          {TICKS.map((a) => (
            <line
              key={a}
              x1="70"
              y1="5.6"
              x2="70"
              y2={a % 90 === 0 ? 16.8 : 11.2}
              stroke={a % 90 === 0 ? '#e7e9ec' : 'rgb(255 204 0 / 0.8)'}
              strokeWidth={a % 90 === 0 ? 2.24 : 1.12}
              transform={`rotate(${a} 70 70)`}
            />
          ))}
          {/* Yaw grows counter-clockwise seen from above, SVG rotation clockwise */}
          {yaw !== null && <path d="M70 20 L77 76 L70 70.4 L63 76 Z" fill="#ffcc00" transform={`rotate(${-yaw} 70 70)`} />}
          <circle cx="70" cy="70" r="2.8" fill="#e7e9ec" />
        </svg>
        {/* stacked, this box is not there for the layout */}
        <div className={wide ? 'ml-[30px] flex w-[160px] flex-col pb-1' : 'contents'}>
          <div className={cn('stat-value flex-none', wide ? '!h-[36px] !text-[32px] !leading-[36px]' : '!text-[20px]', yaw === null && 'missing')}>
            <span>{num(yaw, 1)}</span>
            <span className={cn('stat-unit', wide ? '!text-[17.6px]' : '!text-[11px]')}>deg</span>
          </div>
          <div className={cn('w-full', wide && 'mt-8 flex flex-col gap-3')}>
            <Row small={wide ? 'imuWide' : 'imu'} label="Yaw" value={data.yawRateDegS === null ? DASH : `${signed(data.yawRateDegS, 0)} °/s`} />
            <Row small={wide ? 'imuWide' : 'imu'} label="Link" value={link} tone={lost ? 'alarm' : undefined} />
          </div>
        </div>
      </div>
    </DashboardPanel>
  );
}
