import { useEffect, useState } from 'react';
import { DashboardPanel } from './DashboardPanel';
import { Meter, Row, Section, Stat } from './Readouts';
import { DashboardState, Fix } from '@/types/dashboard';
import { age, DASH, num } from '@/lib/format';
import { demo, link } from '@/lib/link';

interface SystemHealthPanelProps {
  data: DashboardState;
  connected: boolean;
  /** only camera, vision and latency (the main page) */
  compact?: boolean;
  className?: string;
}

function useClock() {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => {
    const id = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(id);
  }, []);
  return now.toLocaleTimeString('en-GB');
}

/** Frames that reached this page in the last second. */
function useStreamFps() {
  const [fps, setFps] = useState<number | null>(null);
  useEffect(() => {
    let frames = 0;
    let seen = false;
    const off = link.on('frame', () => {
      frames += 1;
      seen = true;
    });
    const id = setInterval(() => {
      if (seen) setFps(frames);
      frames = 0;
    }, 1000);
    return () => {
      off();
      clearInterval(id);
    };
  }, []);
  return fps;
}

function Confidence({ label, percent, tone }: { label: string; percent: number; tone: 'gold' | 'red' }) {
  return (
    <div className="flex flex-col gap-[3px]">
      <Row label={label} value={percent > 0 ? `${percent.toFixed(0)}%` : DASH} />
      <Meter percent={percent} tone={tone} />
    </div>
  );
}

function fixText(fix: Fix) {
  return fix.state === 'none' ? DASH : `${age(fix.ageMs)} · ${fix.state}`;
}

function FixRow({ label, fix }: { label: string; fix: Fix }) {
  return <Row label={label} value={fixText(fix)} tone={fix.state === 'lost' || fix.state === 'stale' ? 'alarm' : undefined} />;
}

export function SystemHealthPanel({ data, connected, compact, className }: SystemHealthPanelProps) {
  const clock = useClock();
  const streamFps = useStreamFps();
  const v = data.vision;
  return (
    <DashboardPanel
      tag="02"
      title="System Health"
      className={className}
      aside={
        <>
          <span className={demo ? 'demo-flag' : connected ? undefined : 'alarm'}>
            {demo ? 'Demo data' : connected ? 'Link up' : 'No link'}
          </span>{' '}
          · {clock}
        </>
      }
    >
      <div className="flex flex-col gap-[10px]">
        <div className="flex gap-2">
          <Stat label="Camera" value={num(v.captureFps)} unit="fps" />
          <Stat label="Vision" value={num(v.fps)} unit="fps" />
          <Stat label="Latency" value={num(v.latencyMs)} unit="ms" hint="Frame grabbed to positions published" />
        </div>
        {!compact && (
          <>
            <div className="flex gap-2">
              <Stat label="Stream" value={connected ? num(streamFps) : DASH} unit="fps" hint="Frames reaching this page" />
              <Stat label="Infer" value={num(v.inferMs, 1)} unit="ms" hint="Time in the detector" />
              {/* Needs each frame to carry its grab time; not measured yet */}
              <Stat label="Grab→paint" value={DASH} unit="ms" hint="Not measured yet" />
            </div>

            <Section small title="Detection confidence" />
            <Confidence label="Nemesis" percent={v.nemConfidence} tone="gold" />
            <Confidence label="Opponent" percent={v.oppConfidence} tone="red" />

            <Section small title="Fix age" />
            <FixRow label="Nemesis" fix={data.fixes.nemesis} />
            <FixRow label="Opponent" fix={data.fixes.opponent} />
          </>
        )}
      </div>
    </DashboardPanel>
  );
}
