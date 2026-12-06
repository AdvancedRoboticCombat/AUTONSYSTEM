import { useEffect, useRef, useState } from 'react';
import { link, type Vec2, type VisionMessage } from '@/lib/link';
import type { KeepOutBox } from '@/types/dashboard';

export interface ArenaSnapshot {
  detW: number;
  detH: number;
  hasHomography: boolean;
  nemesisSeen: boolean;
  opponentSeen: boolean;
  nemPos: Vec2 | null;
  oppPos: Vec2 | null;
  nemTrail: Vec2[];
  oppTrail: Vec2[];
  arc: Vec2[];
  keepOut: KeepOutBox[];
  hasKeepOut: boolean;
  nemSpeedFtS: number | null;
  oppSpeedFtS: number | null;
  nemCourseDeg: number | null;
  rangeFt: number | null;
  closingRateFtS: number | null;
  arenaBearingDeg: number | null;
  lastUpdateMs: number;
}

const EMPTY_SNAPSHOT: ArenaSnapshot = {
  detW: 0,
  detH: 0,
  hasHomography: false,
  nemesisSeen: false,
  opponentSeen: false,
  nemPos: null,
  oppPos: null,
  nemTrail: [],
  oppTrail: [],
  arc: [],
  keepOut: [],
  hasKeepOut: false,
  nemSpeedFtS: null,
  oppSpeedFtS: null,
  nemCourseDeg: null,
  rangeFt: null,
  closingRateFtS: null,
  arenaBearingDeg: null,
  lastUpdateMs: 0,
};

const MAX_TRAIL_POINTS = 56;
const MIN_TRAIL_STEP_FT = 0.28;
const PUBLISH_INTERVAL_MS = 65; // ~15 Hz smooth UI updates without churning React at 120 FPS

function dist(a: Vec2, b: Vec2): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/**
 * Tracks live arena-space robot positions, path trails, painted keep-out walls,
 * predicted policy arc, and smoothed real-time kinematics (speed, range, closing rate, bearing).
 */
export function useArenaTelemetry(): ArenaSnapshot {
  const [snapshot, setSnapshot] = useState<ArenaSnapshot>(EMPTY_SNAPSHOT);

  const stateRef = useRef({
    detW: 0,
    detH: 0,
    hasHomography: false,
    nemesisSeen: false,
    opponentSeen: false,
    nemPos: null as Vec2 | null,
    oppPos: null as Vec2 | null,
    nemTrail: [] as Vec2[],
    oppTrail: [] as Vec2[],
    arc: [] as Vec2[],
    keepOut: [] as KeepOutBox[],
    hasKeepOut: false,
    prevNem: null as { pos: Vec2; t: number } | null,
    prevOpp: null as { pos: Vec2; t: number } | null,
    prevRange: null as { dist: number; t: number } | null,
    nemSpeedFtS: null as number | null,
    oppSpeedFtS: null as number | null,
    nemCourseDeg: null as number | null,
    rangeFt: null as number | null,
    closingRateFtS: null as number | null,
    arenaBearingDeg: null as number | null,
    lastUpdateMs: 0,
    dirty: false,
  });

  useEffect(() => {
    const pushTrail = (trail: Vec2[], p: Vec2) => {
      if (trail.length === 0 || dist(trail[trail.length - 1], p) >= MIN_TRAIL_STEP_FT) {
        trail.push({ x: p.x, y: p.y });
        if (trail.length > MAX_TRAIL_POINTS) {
          trail.shift();
        }
      }
    };

    const offVision = link.on('vision', (msg: VisionMessage) => {
      const s = stateRef.current;
      const nowS = typeof msg.ts === 'number' && Number.isFinite(msg.ts) ? msg.ts : performance.now() / 1000;
      s.detW = msg.detW;
      s.detH = msg.detH;
      s.hasHomography = Array.isArray(msg.invHomog) && msg.invHomog.length === 9;
      s.nemesisSeen = msg.nemesis !== null;
      s.opponentSeen = msg.opponent !== null;
      s.nemPos = msg.nemesisHomog ? { x: msg.nemesisHomog.x, y: msg.nemesisHomog.y } : null;
      s.oppPos = msg.opponentHomog ? { x: msg.opponentHomog.x, y: msg.opponentHomog.y } : null;
      if (Array.isArray(msg.keepOut)) {
        s.keepOut = msg.keepOut;
        s.hasKeepOut = true;
      }

      if (s.nemPos) {
        pushTrail(s.nemTrail, s.nemPos);
        if (s.prevNem) {
          const dt = nowS - s.prevNem.t;
          if (dt > 0.015 && dt < 1.0) {
            const dx = s.nemPos.x - s.prevNem.pos.x;
            const dy = s.nemPos.y - s.prevNem.pos.y;
            const instSpeed = Math.hypot(dx, dy) / dt;
            if (instSpeed < 60) {
              s.nemSpeedFtS = s.nemSpeedFtS === null ? instSpeed : s.nemSpeedFtS * 0.72 + instSpeed * 0.28;
              if (instSpeed > 0.65) {
                s.nemCourseDeg = (Math.atan2(dy, dx) * 180) / Math.PI;
              }
            }
          } else if (dt >= 1.0) {
            s.nemSpeedFtS = 0;
          }
        }
        s.prevNem = { pos: s.nemPos, t: nowS };
      } else {
        s.prevNem = null;
        s.nemSpeedFtS = null;
      }

      if (s.oppPos) {
        pushTrail(s.oppTrail, s.oppPos);
        if (s.prevOpp) {
          const dt = nowS - s.prevOpp.t;
          if (dt > 0.015 && dt < 1.0) {
            const instSpeed = dist(s.oppPos, s.prevOpp.pos) / dt;
            if (instSpeed < 60) {
              s.oppSpeedFtS = s.oppSpeedFtS === null ? instSpeed : s.oppSpeedFtS * 0.72 + instSpeed * 0.28;
            }
          } else if (dt >= 1.0) {
            s.oppSpeedFtS = 0;
          }
        }
        s.prevOpp = { pos: s.oppPos, t: nowS };
      } else {
        s.prevOpp = null;
        s.oppSpeedFtS = null;
      }

      if (s.nemPos && s.oppPos) {
        const dx = s.oppPos.x - s.nemPos.x;
        const dy = s.oppPos.y - s.nemPos.y;
        const range = Math.hypot(dx, dy);
        s.rangeFt = range;
        s.arenaBearingDeg = (Math.atan2(dy, dx) * 180) / Math.PI;
        if (s.prevRange) {
          const dt = nowS - s.prevRange.t;
          if (dt > 0.015 && dt < 1.0) {
            const instClosing = (s.prevRange.dist - range) / dt;
            if (Math.abs(instClosing) < 80) {
              s.closingRateFtS =
                s.closingRateFtS === null ? instClosing : s.closingRateFtS * 0.72 + instClosing * 0.28;
            }
          }
        }
        s.prevRange = { dist: range, t: nowS };
      } else {
        s.rangeFt = null;
        s.arenaBearingDeg = null;
        s.closingRateFtS = null;
        s.prevRange = null;
      }

      s.lastUpdateMs = performance.now();
      s.dirty = true;
    });

    const offArc = link.on('arc', (points: Vec2[]) => {
      stateRef.current.arc = points ?? [];
      stateRef.current.dirty = true;
    });

    const timer = window.setInterval(() => {
      const s = stateRef.current;
      if (!s.dirty) return;
      s.dirty = false;
      setSnapshot({
        detW: s.detW,
        detH: s.detH,
        hasHomography: s.hasHomography,
        nemesisSeen: s.nemesisSeen,
        opponentSeen: s.opponentSeen,
        nemPos: s.nemPos,
        oppPos: s.oppPos,
        nemTrail: [...s.nemTrail],
        oppTrail: [...s.oppTrail],
        arc: [...s.arc],
        keepOut: [...s.keepOut],
        hasKeepOut: s.hasKeepOut,
        nemSpeedFtS: s.nemSpeedFtS,
        oppSpeedFtS: s.oppSpeedFtS,
        nemCourseDeg: s.nemCourseDeg,
        rangeFt: s.rangeFt,
        closingRateFtS: s.closingRateFtS,
        arenaBearingDeg: s.arenaBearingDeg,
        lastUpdateMs: s.lastUpdateMs,
      });
    }, PUBLISH_INTERVAL_MS);

    return () => {
      offVision();
      offArc();
      window.clearInterval(timer);
    };
  }, []);

  return snapshot;
}
