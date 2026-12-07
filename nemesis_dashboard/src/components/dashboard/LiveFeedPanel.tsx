import { MouseEvent, useEffect, useRef, useState } from 'react';
import { Maximize, Minimize } from 'lucide-react';
import { DashboardPanel } from './DashboardPanel';
import { ArenaHud, EngagementHud } from './FeedHud';
import { SlantButton, SlantPill, SlantTone } from './Readouts';
import { containRect, drawFeed, HOMOG_POINT_COUNT } from '@/lib/feedDraw';
import { demo, link, type Vec2, type VisionMessage } from '@/lib/link';
import { num } from '@/lib/format';
import { Authority, DashboardState } from '@/types/dashboard';

const PANEL_FEED_HEIGHT = 700;  // full screen scales the overlays up from a feed this tall
const SCREEN_HEIGHT = 1080;
const VISION_STALE_MS = 1000;   // outlines older than the picture by this are not drawn
const FRAMES_STALLED_MS = 1500;

const MODES: Record<Authority, { text: string; tone: SlantTone }> = {
  autonomous: { text: 'Autonomous', tone: 'accent' },
  manual: { text: 'Manual', tone: 'solid' },
  waiting: { text: 'Waiting', tone: 'quiet' },
  silent: { text: 'Policy silent', tone: 'red' },
};

function ModePill({ authority, connected, note }: { authority: Authority; connected: boolean; note: string }) {
  // Without a link nobody here knows who is driving
  const mode = connected ? MODES[authority] : { text: 'No link', tone: 'red' as const };
  return (
    <span title={connected ? note : 'No link to the backend'} data-testid="mode-pill" className="my-[-5px] flex flex-none">
      <SlantPill width={300} height={30} lean={7} tone={mode.tone} className="text-[14px] tracking-[3.64px]">
        {/* made-up data must never pass for the robot */}
        {demo ? `Demo · ${mode.text}` : mode.text}
      </SlantPill>
    </span>
  );
}

function useElementSize() {
  const ref = useRef<HTMLDivElement | null>(null);
  const [size, setSize] = useState({ width: 944, height: PANEL_FEED_HEIGHT });
  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    const observer = new ResizeObserver(() => setSize({ width: element.clientWidth, height: element.clientHeight }));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  return [ref, size] as const;
}

interface LiveFeedPanelProps {
  data: DashboardState;
  connected: boolean;
  expanded: boolean;
  onToggleExpand: () => void;
  className?: string;
}

export function LiveFeedPanel({ data, connected, expanded, onToggleExpand, className }: LiveFeedPanelProps) {
  const [outerRef, outer] = useElementSize();
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [aspect, setAspect] = useState(4 / 3); // of the camera picture

  // Everything the drawing loop reads lives in refs: it must not wait for React
  const frameRef = useRef<ImageBitmap | null>(null);
  const visionRef = useRef<VisionMessage | null>(null);
  const clicksRef = useRef<Vec2[]>([]);
  const arcRef = useRef<Vec2[]>([]);
  const frameAtRef = useRef(0);
  const visionAtRef = useRef(0);
  const dirtyRef = useRef(true);
  const kRef = useRef(1);

  // Full screen: the picture keeps its shape, and the overlays sit on the picture
  const box = expanded
    ? containRect(aspect, 1, outer.width, outer.height)
    : { dw: outer.width, dh: outer.height };
  const k = expanded ? box.dh / PANEL_FEED_HEIGHT : 1;
  const m = box.dh / SCREEN_HEIGHT;
  kRef.current = k;
  dirtyRef.current = true; // size or mode may have changed

  useEffect(() => {
    let unmounted = false;
    // The backend sends the next frame only after "ready", so there is never
    // more than one in flight and the picture cannot lag behind.
    const offFrame = link.on('frame', async (data) => {
      try {
        const bitmap = await createImageBitmap(new Blob([data], { type: 'image/jpeg' }));
        if (unmounted) {
          bitmap.close();
          return;
        }
        frameRef.current?.close();
        frameRef.current = bitmap;
        frameAtRef.current = performance.now();
        dirtyRef.current = true;
        setAspect(Math.round((bitmap.width / bitmap.height) * 1000) / 1000);
      } catch {
        // A damaged frame: skip it
      } finally {
        if (!unmounted) link.send({ type: 'ready' });
      }
    });
    const offs = [
      offFrame,
      link.on('vision', (vision) => {
        visionRef.current = vision;
        visionAtRef.current = performance.now();
        dirtyRef.current = true;
      }),
      link.on('arc', (arc) => {
        arcRef.current = arc ?? [];
        dirtyRef.current = true;
      }),
      link.on('open', () => (dirtyRef.current = true)),
      link.on('close', () => (dirtyRef.current = true)),
    ];

    // Redraw now and then even if nothing arrives, to say that nothing arrives
    const tick = window.setInterval(() => (dirtyRef.current = true), 500);
    const onResize = () => (dirtyRef.current = true);
    window.addEventListener('resize', onResize);

    let raf = 0;
    const draw = () => {
      raf = requestAnimationFrame(draw);
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext('2d');
      if (!dirtyRef.current || !canvas || !ctx || !canvas.clientWidth) return;
      dirtyRef.current = false;

      // Backing store in real screen pixels (the stage is scaled), drawing in layout pixels
      const { width, height } = canvas.getBoundingClientRect();
      const ratio = window.devicePixelRatio || 1;
      const bw = Math.round(width * ratio);
      const bh = Math.round(height * ratio);
      if (canvas.width !== bw || canvas.height !== bh) {
        canvas.width = bw;
        canvas.height = bh;
      }
      const cw = canvas.clientWidth;
      const ch = canvas.clientHeight;
      ctx.setTransform(bw / cw, 0, 0, bh / ch, 0, 0);

      const quiet = performance.now() - frameAtRef.current;
      const current = visionRef.current && frameAtRef.current - visionAtRef.current < VISION_STALE_MS;
      drawFeed(ctx, cw, ch, {
        frame: frameRef.current,
        vision: current ? visionRef.current : null,
        clicks: clicksRef.current,
        arc: arcRef.current,
        warning: !frameRef.current ? null
          : demo ? 'DEMO DATA // NOT CONNECTED TO THE ROBOT'
          : !link.connected ? 'NO LINK // PICTURE FROZEN'
          : quiet > FRAMES_STALLED_MS ? `NO NEW FRAMES FOR ${Math.floor(quiet / 1000)} s`
          : null,
        k: kRef.current,
      });
    };
    raf = requestAnimationFrame(draw);

    return () => {
      unmounted = true;
      cancelAnimationFrame(raf);
      window.clearInterval(tick);
      window.removeEventListener('resize', onResize);
      offs.forEach((off) => off());
      frameRef.current?.close();
      frameRef.current = null;
    };
  }, []);

  // A click on the picture: one floor-mapping point, in camera pixels
  const handleClick = (event: MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    const frame = frameRef.current;
    const vision = visionRef.current;
    if (!canvas || !frame || !vision) return;
    const rect = canvas.getBoundingClientRect();
    const x = ((event.clientX - rect.left) * canvas.clientWidth) / rect.width;
    const y = ((event.clientY - rect.top) * canvas.clientHeight) / rect.height;
    const r = containRect(frame.width, frame.height, canvas.clientWidth, canvas.clientHeight);
    const point = { x: ((x - r.dx) * vision.detW) / r.dw, y: ((y - r.dy) * vision.detH) / r.dh };
    // Mirror the backend: keep at most HOMOG_POINT_COUNT points
    clicksRef.current = [...clicksRef.current, point].slice(-HOMOG_POINT_COUNT);
    dirtyRef.current = true;
    link.send({ type: 'canvas-click', x: point.x, y: point.y });
  };

  const inset = 14;
  const fps = data.vision.captureFps;

  return (
    <DashboardPanel
      tag="01"
      title="Live Feed"
      className={className}
      center={<ModePill authority={data.authority} connected={connected} note={data.authorityNote} />}
      aside={<span className="inline-block min-w-[48px] text-right">{connected && fps !== null ? `${num(fps)} fps` : ''}</span>}
    >
      <div ref={outerRef} className={expanded ? 'feed-full' : 'feed'}>
        <div className="relative" style={expanded ? { width: box.dw, height: box.dh } : { width: '100%', height: '100%' }}>
          <canvas ref={canvasRef} className="block h-full w-full" onClick={handleClick} aria-label="Camera feed" />
          <div className="feed-vignette" />

          <div className="feed-layer" style={{ width: box.dw / k, height: box.dh / k, transform: `scale(${k})` }}>
            <span className="bracket" style={{ left: inset, top: inset, borderLeftWidth: 2, borderTopWidth: 2 }} />
            <span className="bracket" style={{ right: inset, top: inset, borderRightWidth: 2, borderTopWidth: 2 }} />
            <span className="bracket" style={{ right: inset, bottom: inset, borderRightWidth: 2, borderBottomWidth: 2 }} />
            <span className="bracket" style={{ left: inset, bottom: inset, borderLeftWidth: 2, borderBottomWidth: 2 }} />

            <div className="absolute right-[30px] top-[30px] flex items-center gap-[10px]">
              <SlantButton
                width={190}
                height={28}
                lean={7}
                disabled={!connected}
                onClick={() => link.send({ type: 'action', key: 'fight_video_btn_pressed' })}
                title="Play the recorded fight through the detector instead of the camera (press again to restart)"
                className="text-[10px] tracking-[1.8px]"
              >
                Run fight video
              </SlantButton>
              <button
                type="button"
                className="feed-expand"
                onClick={onToggleExpand}
                title={expanded ? 'Collapse camera' : 'Expand camera'}
                aria-label={expanded ? 'Collapse camera' : 'Expand camera'}
              >
                {expanded ? <Minimize size={16} /> : <Maximize size={16} />}
              </button>
            </div>

            <span className="feed-hint">Click the feed to set arena points</span>
          </div>

          {expanded && (
            <>
              <EngagementHud data={data.engagement} style={{ left: 46 * m, top: 46 * m, transform: `scale(${m})` }} />
              <ArenaHud data={data.arena} bandDir={data.fight.bandDir} style={{ left: 46 * m, bottom: 46 * m, transform: `scale(${m})` }} />
            </>
          )}
        </div>
      </div>
    </DashboardPanel>
  );
}
