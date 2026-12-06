import { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeftRight,
  Check,
  Crosshair,
  Eraser,
  Film,
  Grid,
  Maximize2,
  Minimize2,
  Paintbrush,
  RotateCcw,
  Save,
  Trash2,
  Undo2,
  Video,
} from 'lucide-react';
import { link, type LensModel, type SegmentPolygon, type Vec2 } from '@/lib/link';
import type { HealthSummary, KeepOutBox, SystemHealth } from '@/types/dashboard';

function lerp(a: number, b: number, t: number) {
  return a + (b - a) * t;
}

function lerpVec(curr: Vec2, target: Vec2, t: number): Vec2 {
  return { x: lerp(curr.x, target.x, t), y: lerp(curr.y, target.y, t) };
}

function containRect(detW: number, detH: number, cw: number, ch: number) {
  const scale = Math.min(cw / detW, ch / detH);
  const dw = detW * scale;
  const dh = detH * scale;
  const dx = (cw - dw) / 2;
  const dy = (ch - dh) / 2;
  return { dx, dy, dw, dh, scale };
}

function applyHomography(H: number[], x: number, y: number): Vec2 {
  const w = H[6] * x + H[7] * y + H[8];
  return {
    x: (H[0] * x + H[1] * y + H[2]) / w,
    y: (H[3] * x + H[4] * y + H[5]) / w,
  };
}

function undistortPixel(p: Vec2, lens: LensModel | null): Vec2 {
  if (!lens) return p;
  const dx = (p.x - lens.cx) / lens.norm;
  const dy = (p.y - lens.cy) / lens.norm;
  const rd2 = dx * dx + dy * dy;
  const denom = Math.max(1e-6, 1 + lens.k1 * rd2);
  return {
    x: lens.cx + (dx * lens.norm) / denom,
    y: lens.cy + (dy * lens.norm) / denom,
  };
}

function distortPixel(p: Vec2, lens: LensModel | null): Vec2 {
  if (!lens) return p;
  const dx = (p.x - lens.cx) / lens.norm;
  const dy = (p.y - lens.cy) / lens.norm;
  const ru2 = dx * dx + dy * dy;
  const disc = Math.max(1e-9, 1 - 4 * lens.k1 * ru2);
  const scale = 2 / (1 + Math.sqrt(disc));
  return {
    x: lens.cx + dx * lens.norm * scale,
    y: lens.cy + dy * lens.norm * scale,
  };
}

/** Merge painted grid cells ("col,row") into minimal [x0, x1, y0, y1] boxes in arena feet. */
function mergeWallCells(cells: Set<string>, cellFt: number, arenaW: number, arenaH: number): KeepOutBox[] {
  const byRow = new Map<number, number[]>();
  for (const key of cells) {
    const [cStr, rStr] = key.split(',');
    const c = parseInt(cStr, 10);
    const r = parseInt(rStr, 10);
    if (!Number.isFinite(c) || !Number.isFinite(r)) continue;
    const arr = byRow.get(r) ?? [];
    arr.push(c);
    byRow.set(r, arr);
  }
  const rows = Array.from(byRow.keys()).sort((a, b) => a - b);
  const hSpans: KeepOutBox[] = [];
  for (const r of rows) {
    const cols = (byRow.get(r) ?? []).sort((a, b) => a - b);
    let start = cols[0];
    let prev = cols[0];
    for (let i = 1; i <= cols.length; i++) {
      if (i < cols.length && cols[i] === prev + 1) {
        prev = cols[i];
      } else {
        const x0 = Math.max(0, start * cellFt);
        const x1 = Math.min(arenaW, (prev + 1) * cellFt);
        const y0 = Math.max(0, r * cellFt);
        const y1 = Math.min(arenaH, (r + 1) * cellFt);
        if (x1 > x0 && y1 > y0) hSpans.push([x0, x1, y0, y1]);
        if (i < cols.length) {
          start = cols[i];
          prev = cols[i];
        }
      }
    }
  }
  // Vertically merge spans with identical [x0, x1] and touching y
  const merged: KeepOutBox[] = [];
  for (const box of hSpans) {
    const match = merged.find(
      (m) =>
        Math.abs(m[0] - box[0]) < 1e-4 &&
        Math.abs(m[1] - box[1]) < 1e-4 &&
        Math.abs(m[3] - box[2]) < 1e-4,
    );
    if (match) match[3] = box[3];
    else merged.push([...box]);
  }
  return merged;
}

/** Measure the open interior floor span (width_ft x height_ft) reachable from the
 *  unpainted cell closest to arena center, so the operator sees live playable wall-to-wall
 *  lengths in feet as they paint subsquares. */
function computeOpenInteriorFt(
  cells: Set<string>,
  cellFt: number,
  arenaW: number,
  arenaH: number,
): { wFt: number; hFt: number; openAreaSqFt: number } | null {
  const cols = Math.max(1, Math.ceil(arenaW / cellFt));
  const rows = Math.max(1, Math.ceil(arenaH / cellFt));
  const cMid = (cols - 1) / 2;
  const rMid = (rows - 1) / 2;
  let startC = -1;
  let startR = -1;
  let bestD = Infinity;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      if (cells.has(`${c},${r}`)) continue;
      const d = (c - cMid) * (c - cMid) + (r - rMid) * (r - rMid);
      if (d < bestD) {
        bestD = d;
        startC = c;
        startR = r;
      }
    }
  }
  if (startC < 0) return null;
  const visited = new Uint8Array(cols * rows);
  const queue: number[] = [startR * cols + startC];
  visited[startR * cols + startC] = 1;
  let minC = startC;
  let maxC = startC;
  let minR = startR;
  let maxR = startR;
  let count = 0;
  for (let head = 0; head < queue.length; head++) {
    const idx = queue[head];
    const r = Math.floor(idx / cols);
    const c = idx - r * cols;
    count++;
    if (c < minC) minC = c;
    if (c > maxC) maxC = c;
    if (r < minR) minR = r;
    if (r > maxR) maxR = r;
    const nbrs = [
      [c - 1, r],
      [c + 1, r],
      [c, r - 1],
      [c, r + 1],
    ];
    for (const [nc, nr] of nbrs) {
      if (nc < 0 || nc >= cols || nr < 0 || nr >= rows) continue;
      const nIdx = nr * cols + nc;
      if (visited[nIdx] || cells.has(`${nc},${nr}`)) continue;
      visited[nIdx] = 1;
      queue.push(nIdx);
    }
  }
  const wFt = Math.min(arenaW, (maxC - minC + 1) * cellFt);
  const hFt = Math.min(arenaH, (maxR - minR + 1) * cellFt);
  return { wFt, hFt, openAreaSqFt: count * cellFt * cellFt };
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function drawSegmentMask(
  ctx: CanvasRenderingContext2D,
  polygon: SegmentPolygon,
  dx: number,
  dy: number,
  scale: number,
  fillColor: string,
  strokeColor: string,
) {
  if (polygon.length < 3) return;
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(dx + polygon[0][0] * scale, dy + polygon[0][1] * scale);
  for (let i = 1; i < polygon.length; i++) {
    ctx.lineTo(dx + polygon[i][0] * scale, dy + polygon[i][1] * scale);
  }
  ctx.closePath();
  ctx.fillStyle = fillColor;
  ctx.fill();
  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.restore();
}

function drawRobotReticle(
  ctx: CanvasRenderingContext2D,
  p: Vec2,
  label: string,
  color: string,
  sublabel?: string,
) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.arc(p.x, p.y, 10, 0, Math.PI * 2);
  ctx.stroke();

  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(p.x - 15, p.y);
  ctx.lineTo(p.x - 10, p.y);
  ctx.moveTo(p.x + 10, p.y);
  ctx.lineTo(p.x + 15, p.y);
  ctx.moveTo(p.x, p.y - 15);
  ctx.lineTo(p.x, p.y - 10);
  ctx.moveTo(p.x, p.y + 10);
  ctx.lineTo(p.x, p.y + 15);
  ctx.stroke();

  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(p.x, p.y, 3.2, 0, Math.PI * 2);
  ctx.fill();

  const text = sublabel ? `${label}  ${sublabel}` : label;
  ctx.font = '600 10.5px "Liberation Mono", "DejaVu Sans Mono", monospace';
  const metrics = ctx.measureText(text);
  const padX = 6;
  const boxW = metrics.width + padX * 2 + 8;
  const boxH = 18;
  const bx = p.x + 14;
  const by = p.y - 22;

  drawRoundedRect(ctx, bx, by, boxW, boxH, 4);
  ctx.fillStyle = 'rgba(8, 10, 15, 0.84)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.14)';
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(bx + 6, by + boxH / 2, 2.5, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = '#F1F5F9';
  ctx.fillText(text, bx + 12, by + 12.5);
  ctx.restore();
}

function drawHomogProjection(ctx: CanvasRenderingContext2D, p: Vec2, color: string) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.moveTo(p.x - 5, p.y - 5);
  ctx.lineTo(p.x + 5, p.y + 5);
  ctx.moveTo(p.x + 5, p.y - 5);
  ctx.lineTo(p.x - 5, p.y + 5);
  ctx.stroke();
  ctx.restore();
}

function drawHomogPoint(ctx: CanvasRenderingContext2D, p: Vec2, index: number, total: number) {
  ctx.save();
  const isLatest = index === total - 1;
  ctx.strokeStyle = '#FDE047';
  ctx.lineWidth = isLatest ? 2 : 1.5;
  ctx.beginPath();
  ctx.arc(p.x, p.y, isLatest ? 7 : 5.5, 0, Math.PI * 2);
  ctx.stroke();

  ctx.fillStyle = isLatest ? '#FDE047' : 'rgba(253, 224, 71, 0.55)';
  ctx.beginPath();
  ctx.arc(p.x, p.y, 2.5, 0, Math.PI * 2);
  ctx.fill();

  const label = `H${index + 1}`;
  ctx.font = '600 10px "Liberation Mono", "DejaVu Sans Mono", monospace';
  const w = ctx.measureText(label).width + 10;
  const bx = p.x + 10;
  const by = p.y - 15;
  drawRoundedRect(ctx, bx, by, w, 16, 3);
  ctx.fillStyle = 'rgba(8, 10, 15, 0.86)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(253, 224, 71, 0.45)';
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.fillStyle = '#FDE047';
  ctx.fillText(label, bx + 5, by + 11.5);
  ctx.restore();
}

const DEFAULT_HOMOG_POINT_COUNT = 4;

interface LiveFeedPanelProps {
  expanded?: boolean;
  onToggleExpand?: () => void;
  systemHealth?: SystemHealth;
  health?: HealthSummary;
}

export function LiveFeedPanel({
  expanded = false,
  onToggleExpand,
  systemHealth,
  health,
}: LiveFeedPanelProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const lastBmpRef = useRef<ImageBitmap | null>(null);
  const detSizeRef = useRef<{ w: number; h: number }>({ w: 1280, h: 720 });

  const targetNemRef = useRef<Vec2 | null>(null);
  const targetOppRef = useRef<Vec2 | null>(null);
  const currNemRef = useRef<Vec2 | null>(null);
  const currOppRef = useRef<Vec2 | null>(null);

  const homogPointsRef = useRef<Vec2[]>([]);
  const nemHomogRef = useRef<Vec2 | null>(null);
  const oppHomogRef = useRef<Vec2 | null>(null);

  // Forward & inverse homography matrices (pixel↔world), radial lens model, and keep-out boxes
  const homogRef = useRef<number[] | null>(null);
  const invHomogRef = useRef<number[] | null>(null);
  const lensRef = useRef<LensModel | null>(null);
  const keepOutRef = useRef<KeepOutBox[]>([]);

  const nemSegRef = useRef<SegmentPolygon | null>(null);
  const oppSegRef = useRef<SegmentPolygon | null>(null);
  const predictedArcRef = useRef<Vec2[]>([]);

  const [hasSignal, setHasSignal] = useState(false);
  const [resolution, setResolution] = useState<{ w: number; h: number } | null>(null);
  const [localClickCount, setLocalClickCount] = useState(0);
  const [hasLiveHomog, setHasLiveHomog] = useState(false);
  const [savedKeepOutCount, setSavedKeepOutCount] = useState(0);

  // Click-to-draw 4-corner arena mapping state + refs for canvas draw loop
  const [mappingMode, setMappingMode] = useState(false);
  const [arenaW, setArenaW] = useState('48');
  const [arenaH, setArenaH] = useState('48');
  const [syncSim2Real, setSyncSim2Real] = useState(true);

  const mappingModeRef = useRef(false);
  const arenaDimsRef = useRef<{ w: number; h: number }>({ w: 48, h: 48 });
  const syncSim2RealRef = useRef(true);

  mappingModeRef.current = mappingMode;
  arenaDimsRef.current = {
    w: Math.max(1, parseFloat(arenaW) || 48),
    h: Math.max(1, parseFloat(arenaH) || 48),
  };
  syncSim2RealRef.current = syncSim2Real;

  // Click-and-drag wall / keep-out painter state + refs
  const [wallMode, setWallMode] = useState(false);
  const [wallErase, setWallErase] = useState(false);
  const [wallCellFt, setWallCellFt] = useState(2);
  const [wallCellCount, setWallCellCount] = useState(0);
  const [openSpanFt, setOpenSpanFt] = useState<{ wFt: number; hFt: number } | null>(null);
  const [wallsSavedFlash, setWallsSavedFlash] = useState(false);

  const wallModeRef = useRef(false);
  const wallEraseRef = useRef(false);
  const wallCellFtRef = useRef(2);
  const wallCellsRef = useRef<Set<string>>(new Set());
  const draggingWallRef = useRef<null | 'paint' | 'erase'>(null);

  wallModeRef.current = wallMode;
  wallEraseRef.current = wallErase;
  wallCellFtRef.current = wallCellFt;

  const homogNeeded =
    health?.homographyNeeded && health.homographyNeeded >= 4
      ? health.homographyNeeded
      : DEFAULT_HOMOG_POINT_COUNT;
  const homogNeededRef = useRef(homogNeeded);
  homogNeededRef.current = homogNeeded;

  // Sync saved arena dimensions & keepOut from backend state when not actively editing
  useEffect(() => {
    if (!mappingMode && health?.arenaWidthFt && health.arenaWidthFt > 0) {
      setArenaW(String(health.arenaWidthFt));
    }
    if (!mappingMode && health?.arenaHeightFt && health.arenaHeightFt > 0) {
      setArenaH(String(health.arenaHeightFt));
    }
  }, [health?.arenaWidthFt, health?.arenaHeightFt, mappingMode]);

  useEffect(() => {
    if (Array.isArray(health?.keepOut)) {
      keepOutRef.current = health.keepOut;
      setSavedKeepOutCount(health.keepOut.length);
    }
  }, [health?.keepOut]);

  // Clear local calibration overlay markers if backend finished or cleared legacy clicks
  const prevBackendClicksRef = useRef<number>(0);
  useEffect(() => {
    const backendClicks = health?.homographyClicks ?? 0;
    if (!mappingModeRef.current && prevBackendClicksRef.current > 0 && backendClicks === 0) {
      homogPointsRef.current = [];
      setLocalClickCount(0);
    }
    prevBackendClicksRef.current = backendClicks;
  }, [health?.homographyClicks]);

  // Escape key collapses fullscreen viewport (or exits map/wall mode first)
  useEffect(() => {
    if (!expanded && !mappingMode && !wallMode) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      if (mappingMode) {
        setMappingMode(false);
        homogPointsRef.current = [];
        setLocalClickCount(0);
        link.send({ type: 'calibration-mode', active: false });
      } else if (wallMode) {
        setWallMode(false);
      } else if (expanded && onToggleExpand) {
        onToggleExpand();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [expanded, mappingMode, wallMode, onToggleExpand]);

  const refreshWallMetrics = (cells: Set<string>, cellFt: number) => {
    setWallCellCount(cells.size);
    const { w: aw, h: ah } = arenaDimsRef.current;
    const span = computeOpenInteriorFt(cells, cellFt, aw, ah);
    setOpenSpanFt(span ? { wFt: span.wFt, hFt: span.hFt } : null);
  };

  const hydrateWallCells = (cellFt: number, sourceBoxes?: KeepOutBox[]) => {
    const next = new Set<string>();
    const { w: aw, h: ah } = arenaDimsRef.current;
    const cols = Math.ceil(aw / cellFt);
    const rows = Math.ceil(ah / cellFt);
    const boxes = sourceBoxes ?? keepOutRef.current;
    for (const [x0, x1, y0, y1] of boxes) {
      for (let r = 0; r < rows; r++) {
        const cy = (r + 0.5) * cellFt;
        if (cy < y0 || cy > y1) continue;
        for (let c = 0; c < cols; c++) {
          const cx = (c + 0.5) * cellFt;
          if (cx >= x0 && cx <= x1) next.add(`${c},${r}`);
        }
      }
    }
    wallCellsRef.current = next;
    refreshWallMetrics(next, cellFt);
  };

  const toggleMappingMode = () => {
    setWallMode(false);
    setMappingMode((prev) => {
      const next = !prev;
      if (!next) {
        homogPointsRef.current = [];
        setLocalClickCount(0);
      }
      link.send({ type: 'calibration-mode', active: next });
      return next;
    });
  };

  const toggleWallMode = () => {
    setWallMode((prev) => {
      const next = !prev;
      if (next) {
        if (mappingModeRef.current) {
          setMappingMode(false);
          homogPointsRef.current = [];
          setLocalClickCount(0);
          link.send({ type: 'calibration-mode', active: false });
        }
        hydrateWallCells(wallCellFtRef.current);
      }
      return next;
    });
  };

  const saveWalls = () => {
    const { w, h } = arenaDimsRef.current;
    const boxes = mergeWallCells(wallCellsRef.current, wallCellFtRef.current, w, h);
    keepOutRef.current = boxes;
    setSavedKeepOutCount(boxes.length);
    link.send({ type: 'set-keep-out', boxes });
    setWallsSavedFlash(true);
    window.setTimeout(() => setWallsSavedFlash(false), 1500);
  };

  const sendArena = () => {
    const pts = homogPointsRef.current;
    if (pts.length !== 4) return;
    const { w, h } = arenaDimsRef.current;
    link.send({
      type: 'set-arena',
      width_ft: w,
      height_ft: h,
      points: pts.map((p) => [p.x, p.y] as [number, number]),
      sync_sim2real: syncSim2RealRef.current,
    });
  };

  const paintWallAtEvent = (e: React.MouseEvent<HTMLCanvasElement>, action: 'paint' | 'erase') => {
    const canvas = canvasRef.current;
    const H = homogRef.current;
    if (!canvas || !H) return;
    const rect = canvas.getBoundingClientRect();
    const cx = e.clientX - rect.left;
    const cy = e.clientY - rect.top;
    const { w: detW, h: detH } = detSizeRef.current;
    // Use CSS dimensions (rect.width/height) because drawLoop scales canvas by DPR
    const { dx, dy, scale } = containRect(detW, detH, rect.width, rect.height);
    const detX = (cx - dx) / scale;
    const detY = (cy - dy) / scale;
    const u = undistortPixel({ x: detX, y: detY }, lensRef.current);
    const world = applyHomography(H, u.x, u.y);
    const { w: aw, h: ah } = arenaDimsRef.current;
    if (!Number.isFinite(world.x) || !Number.isFinite(world.y)) return;
    if (world.x < 0 || world.x > aw || world.y < 0 || world.y > ah) return;
    const cellFt = wallCellFtRef.current;
    const maxCol = Math.max(0, Math.ceil(aw / cellFt) - 1);
    const maxRow = Math.max(0, Math.ceil(ah / cellFt) - 1);
    const col = Math.min(maxCol, Math.max(0, Math.floor(world.x / cellFt)));
    const row = Math.min(maxRow, Math.max(0, Math.floor(world.y / cellFt)));
    const key = `${col},${row}`;
    const set = wallCellsRef.current;
    if (action === 'paint') {
      if (!set.has(key)) {
        set.add(key);
        refreshWallMetrics(set, cellFt);
      }
    } else if (set.has(key)) {
      set.delete(key);
      refreshWallMetrics(set, cellFt);
    }
  };

  const handleClickRef = useRef<(e: React.MouseEvent<HTMLCanvasElement>) => void>(() => {});

  useEffect(() => {
    let unmounted = false;

    const offFrame = link.on('frame', async (data) => {
      try {
        const bmp = await createImageBitmap(new Blob([data], { type: 'image/jpeg' }));
        if (unmounted) {
          bmp.close();
          return;
        }
        const prev = lastBmpRef.current;
        lastBmpRef.current = bmp;
        if (prev) prev.close();
        setHasSignal((prevSig) => (prevSig ? prevSig : true));
      } catch {
        // Skip damaged JPEG
      } finally {
        if (!unmounted) link.send({ type: 'ready' });
      }
    });

    const offVision = link.on('vision', (payload) => {
      const prevSize = detSizeRef.current;
      detSizeRef.current = { w: payload.detW, h: payload.detH };
      if (prevSize.w !== payload.detW || prevSize.h !== payload.detH) {
        setResolution({ w: payload.detW, h: payload.detH });
      }

      targetNemRef.current = payload.nemesis
        ? { x: payload.nemesis.cx, y: payload.nemesis.cy }
        : null;
      targetOppRef.current = payload.opponent
        ? { x: payload.opponent.cx, y: payload.opponent.cy }
        : null;

      nemHomogRef.current = payload.nemesisHomog ?? null;
      oppHomogRef.current = payload.opponentHomog ?? null;

      homogRef.current = payload.homog ?? null;
      invHomogRef.current = payload.invHomog ?? null;
      lensRef.current = payload.lens ?? null;
      if (Array.isArray(payload.keepOut)) {
        keepOutRef.current = payload.keepOut;
        setSavedKeepOutCount((prev) => (prev === payload.keepOut!.length ? prev : payload.keepOut!.length));
      }

      setHasLiveHomog((prev) => {
        const next = Array.isArray(payload.invHomog) && payload.invHomog.length === 9;
        return prev === next ? prev : next;
      });

      nemSegRef.current = payload.nemesisSegment ?? null;
      oppSegRef.current = payload.opponentSegment ?? null;

      if (targetNemRef.current && !currNemRef.current) {
        currNemRef.current = { ...targetNemRef.current };
      } else if (!targetNemRef.current) {
        currNemRef.current = null;
      }

      if (targetOppRef.current && !currOppRef.current) {
        currOppRef.current = { ...targetOppRef.current };
      } else if (!targetOppRef.current) {
        currOppRef.current = null;
      }
    });

    const offArc = link.on('arc', (arc) => {
      predictedArcRef.current = arc ?? [];
    });

    let rafId = 0;

    const drawLoop = () => {
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext('2d');
      const bmp = lastBmpRef.current;

      if (canvas && ctx) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const cssW = canvas.clientWidth;
        const cssH = canvas.clientHeight;
        const targetW = Math.max(1, Math.round(cssW * dpr));
        const targetH = Math.max(1, Math.round(cssH * dpr));

        if (canvas.width !== targetW || canvas.height !== targetH) {
          canvas.width = targetW;
          canvas.height = targetH;
        }

        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, cssW, cssH);

        if (bmp) {
          const { w: detW, h: detH } = detSizeRef.current;
          const { dx, dy, dw, dh, scale } = containRect(detW, detH, cssW, cssH);
          ctx.drawImage(bmp, dx, dy, dw, dh);

          const nemH = nemHomogRef.current;
          const oppH = oppHomogRef.current;
          const invH = invHomogRef.current;
          const lens = lensRef.current;

          // World-space overlays projected through inverse homography + radial lens distortion
          if (invH) {
            const worldToCanvas = (wx: number, wy: number): Vec2 => {
              const det = distortPixel(applyHomography(invH, wx, wy), lens);
              return { x: dx + det.x * scale, y: dy + det.y * scale };
            };

            const drawWorldQuad = (
              x0: number,
              x1: number,
              y0: number,
              y1: number,
              fill: string,
              stroke: string,
              subdiv: number,
            ) => {
              ctx.beginPath();
              const start = worldToCanvas(x0, y0);
              ctx.moveTo(start.x, start.y);
              for (let s = 1; s <= subdiv; s++) {
                const pt = worldToCanvas(x0 + ((x1 - x0) * s) / subdiv, y0);
                ctx.lineTo(pt.x, pt.y);
              }
              for (let s = 1; s <= subdiv; s++) {
                const pt = worldToCanvas(x1, y0 + ((y1 - y0) * s) / subdiv);
                ctx.lineTo(pt.x, pt.y);
              }
              for (let s = 1; s <= subdiv; s++) {
                const pt = worldToCanvas(x1 - ((x1 - x0) * s) / subdiv, y1);
                ctx.lineTo(pt.x, pt.y);
              }
              for (let s = 1; s < subdiv; s++) {
                const pt = worldToCanvas(x0, y1 - ((y1 - y0) * s) / subdiv);
                ctx.lineTo(pt.x, pt.y);
              }
              ctx.closePath();
              ctx.fillStyle = fill;
              ctx.fill();
              ctx.strokeStyle = stroke;
              ctx.lineWidth = 1.2;
              ctx.stroke();
            };

            // Curved arena floor grid while mapping or painting walls
            if (mappingModeRef.current || wallModeRef.current) {
              const { w: aw, h: ah } = arenaDimsRef.current;
              const step = wallModeRef.current ? wallCellFtRef.current : aw <= 16 && ah <= 16 ? 2 : 4;
              const segs = lens ? 16 : 1;
              const isMajorTile = (v: number) => Math.abs(v % 4) < 1e-4 || Math.abs((v % 4) - 4) < 1e-4;
              ctx.save();
              for (let gx = 0; gx <= aw + 1e-6; gx += step) {
                const major = isMajorTile(gx);
                ctx.strokeStyle = wallModeRef.current
                  ? major
                    ? 'rgba(56, 189, 248, 0.55)'
                    : 'rgba(248, 113, 113, 0.28)'
                  : 'rgba(56, 189, 248, 0.34)';
                ctx.lineWidth = wallModeRef.current && major ? 1.5 : 0.9;
                ctx.beginPath();
                for (let s = 0; s <= segs; s++) {
                  const pt = worldToCanvas(gx, (ah * s) / segs);
                  if (s === 0) ctx.moveTo(pt.x, pt.y);
                  else ctx.lineTo(pt.x, pt.y);
                }
                ctx.stroke();
              }
              for (let gy = 0; gy <= ah + 1e-6; gy += step) {
                const major = isMajorTile(gy);
                ctx.strokeStyle = wallModeRef.current
                  ? major
                    ? 'rgba(56, 189, 248, 0.55)'
                    : 'rgba(248, 113, 113, 0.28)'
                  : 'rgba(56, 189, 248, 0.34)';
                ctx.lineWidth = wallModeRef.current && major ? 1.5 : 0.9;
                ctx.beginPath();
                for (let s = 0; s <= segs; s++) {
                  const pt = worldToCanvas((aw * s) / segs, gy);
                  if (s === 0) ctx.moveTo(pt.x, pt.y);
                  else ctx.lineTo(pt.x, pt.y);
                }
                ctx.stroke();
              }
              ctx.restore();
            }

            // Wall / keep-out zones (editable cells in wallMode, merged boxes otherwise)
            if (wallModeRef.current) {
              const cellFt = wallCellFtRef.current;
              const { w: aw, h: ah } = arenaDimsRef.current;
              ctx.save();
              for (const key of wallCellsRef.current) {
                const [cStr, rStr] = key.split(',');
                const c = parseInt(cStr, 10);
                const r = parseInt(rStr, 10);
                drawWorldQuad(
                  c * cellFt,
                  Math.min(aw, (c + 1) * cellFt),
                  r * cellFt,
                  Math.min(ah, (r + 1) * cellFt),
                  'rgba(239, 68, 68, 0.42)',
                  'rgba(252, 165, 165, 0.9)',
                  1,
                );
              }
              ctx.restore();
            } else if (keepOutRef.current.length > 0) {
              const subdiv = lens ? 8 : 1;
              ctx.save();
              for (const [x0, x1, y0, y1] of keepOutRef.current) {
                drawWorldQuad(
                  x0,
                  x1,
                  y0,
                  y1,
                  'rgba(239, 68, 68, 0.16)',
                  'rgba(248, 113, 113, 0.62)',
                  subdiv,
                );
              }
              ctx.restore();
            }

            // Predicted trajectory arc projected onto arena floor
            const arc = predictedArcRef.current;
            if (arc.length >= 2) {
              ctx.save();
              ctx.beginPath();
              const p0 = worldToCanvas(arc[0].x, arc[0].y);
              ctx.moveTo(p0.x, p0.y);
              for (let i = 1; i < arc.length; i++) {
                const pi = worldToCanvas(arc[i].x, arc[i].y);
                ctx.lineTo(pi.x, pi.y);
              }
              const pLast = worldToCanvas(arc[arc.length - 1].x, arc[arc.length - 1].y);
              const grad = ctx.createLinearGradient(p0.x, p0.y, pLast.x, pLast.y);
              grad.addColorStop(0, 'rgba(45, 212, 191, 0.95)');
              grad.addColorStop(1, 'rgba(45, 212, 191, 0.18)');
              ctx.strokeStyle = grad;
              ctx.lineWidth = 2.5;
              ctx.lineCap = 'round';
              ctx.stroke();

              const prev = worldToCanvas(arc[arc.length - 2].x, arc[arc.length - 2].y);
              const angle = Math.atan2(pLast.y - prev.y, pLast.x - prev.x);
              const headLen = 9;
              ctx.beginPath();
              ctx.moveTo(pLast.x, pLast.y);
              ctx.lineTo(pLast.x - headLen * Math.cos(angle - 0.5), pLast.y - headLen * Math.sin(angle - 0.5));
              ctx.moveTo(pLast.x, pLast.y);
              ctx.lineTo(pLast.x - headLen * Math.cos(angle + 0.5), pLast.y - headLen * Math.sin(angle + 0.5));
              ctx.strokeStyle = 'rgba(45, 212, 191, 0.85)';
              ctx.lineWidth = 2;
              ctx.stroke();
              ctx.restore();
            }

            if (nemH) {
              drawHomogProjection(ctx, worldToCanvas(nemH.x, nemH.y), 'rgba(251, 191, 36, 0.75)');
            }
            if (oppH) {
              drawHomogProjection(ctx, worldToCanvas(oppH.x, oppH.y), 'rgba(125, 211, 252, 0.75)');
            }
          }

          // Segmentation masks (Nemesis Amber, Opponent Cyan)
          const nemSeg = nemSegRef.current;
          const oppSeg = oppSegRef.current;
          if (nemSeg) {
            drawSegmentMask(ctx, nemSeg, dx, dy, scale, 'rgba(245, 158, 11, 0.22)', 'rgba(251, 191, 36, 0.85)');
          }
          if (oppSeg) {
            drawSegmentMask(ctx, oppSeg, dx, dy, scale, 'rgba(56, 189, 248, 0.22)', 'rgba(125, 211, 252, 0.85)');
          }

          // Smooth centroid reticles
          const alpha = 0.25;
          const tNem = targetNemRef.current;
          const tOpp = targetOppRef.current;
          if (tNem && currNemRef.current) currNemRef.current = lerpVec(currNemRef.current, tNem, alpha);
          if (tOpp && currOppRef.current) currOppRef.current = lerpVec(currOppRef.current, tOpp, alpha);

          if (currNemRef.current) {
            const p = {
              x: dx + currNemRef.current.x * scale,
              y: dy + currNemRef.current.y * scale,
            };
            const coordTag = nemH ? `${nemH.x.toFixed(1)}, ${nemH.y.toFixed(1)} ft` : undefined;
            drawRobotReticle(ctx, p, 'NEMESIS', '#F59E0B', coordTag);
          }

          if (currOppRef.current) {
            const p = {
              x: dx + currOppRef.current.x * scale,
              y: dy + currOppRef.current.y * scale,
            };
            const coordTag = oppH ? `${oppH.x.toFixed(1)}, ${oppH.y.toFixed(1)} ft` : undefined;
            drawRobotReticle(ctx, p, 'OPPONENT', '#38BDF8', coordTag);
          }

          // Homography calibration points + arena polygon edges
          const hPts = homogPointsRef.current;
          if (hPts.length >= 2) {
            ctx.save();
            ctx.beginPath();
            ctx.moveTo(dx + hPts[0].x * scale, dy + hPts[0].y * scale);
            for (let i = 1; i < hPts.length; i++) {
              ctx.lineTo(dx + hPts[i].x * scale, dy + hPts[i].y * scale);
            }
            if (mappingModeRef.current) {
              ctx.strokeStyle = 'rgba(253, 224, 71, 0.88)';
              ctx.lineWidth = 2;
              if (hPts.length === 4) {
                ctx.closePath();
                ctx.fillStyle = 'rgba(253, 224, 71, 0.09)';
                ctx.fill();
              }
            } else {
              ctx.strokeStyle = 'rgba(253, 224, 71, 0.35)';
              ctx.setLineDash([4, 4]);
              ctx.lineWidth = 1;
            }
            ctx.stroke();
            ctx.restore();
          }
          for (let i = 0; i < hPts.length; i++) {
            const hp = { x: dx + hPts[i].x * scale, y: dy + hPts[i].y * scale };
            drawHomogPoint(ctx, hp, i, hPts.length);
          }
        }
      }

      rafId = requestAnimationFrame(drawLoop);
    };

    rafId = requestAnimationFrame(drawLoop);

    handleClickRef.current = (e: React.MouseEvent<HTMLCanvasElement>) => {
      // Only accept calibration clicks while Map Arena mode is explicitly active
      if (!mappingModeRef.current) return;
      const canvas = canvasRef.current;
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      const cx = e.clientX - rect.left;
      const cy = e.clientY - rect.top;

      const { w: detW, h: detH } = detSizeRef.current;
      const { dx, dy, scale } = containRect(detW, detH, rect.width, rect.height);
      const detX = (cx - dx) / scale;
      const detY = (cy - dy) / scale;

      if (detX < 0 || detX > detW || detY < 0 || detY > detH) return;

      const pts = homogPointsRef.current;
      if (pts.length >= 4) {
        pts.length = 0;
      }
      pts.push({ x: detX, y: detY });
      setLocalClickCount(pts.length);
      if (pts.length === 4) {
        const { w, h } = arenaDimsRef.current;
        link.send({
          type: 'set-arena',
          width_ft: w,
          height_ft: h,
          points: pts.map((p) => [p.x, p.y] as [number, number]),
          sync_sim2real: syncSim2RealRef.current,
        });
      }
    };

    return () => {
      unmounted = true;
      cancelAnimationFrame(rafId);
      offFrame();
      offVision();
      offArc();

      const prev = lastBmpRef.current;
      if (prev) prev.close();
      lastBmpRef.current = null;
    };
  }, []);

  const handleClearPoints = () => {
    homogPointsRef.current = [];
    setLocalClickCount(0);
    link.send({ type: 'action', key: 'clear_homog_clicks' });
  };

  const handleResetHomog = () => {
    homogPointsRef.current = [];
    setLocalClickCount(0);
    link.send({ type: 'action', key: 'reset_homog' });
  };

  const v = systemHealth?.vision;
  const captureFps = v?.captureFps ?? 0;
  const visionFps = v?.fps ?? 0;
  const latencyMs = v?.latencyMs ?? 0;
  const nemConf = v?.nemConfidence ?? 0;
  const oppConf = v?.oppConfidence ?? 0;
  const fightVideoActive = !!health?.fightVideoActive;
  const swapActive = !!health?.swapActive;
  const homographyLocked = hasLiveHomog || !!health?.homographyReady;
  const frameSizeMismatch = health?.frameSizeMismatch ?? null;
  const clickCount = mappingMode ? localClickCount : 0;

  const cornerPrompts = [
    `Corner 1/4: (0, 0)`,
    `Corner 2/4: (${arenaDimsRef.current.w}, 0)`,
    `Corner 3/4: (${arenaDimsRef.current.w}, ${arenaDimsRef.current.h})`,
    `Corner 4/4: (0, ${arenaDimsRef.current.h})`,
    `Mapped (${arenaDimsRef.current.w}×${arenaDimsRef.current.h} ft) — click to redraw`,
  ];

  const viewport = (
    <div
      className={`relative w-full h-full bg-[#06080D] overflow-hidden select-none ${
        expanded ? 'flex-1' : 'rounded-[10px]'
      }`}
    >
      <canvas
        ref={canvasRef}
        className={`w-full h-full block ${mappingMode || wallMode ? 'cursor-crosshair' : 'cursor-default'}`}
        onClick={(e) => {
          if (mappingModeRef.current && !wallModeRef.current) handleClickRef.current(e);
        }}
        onContextMenu={(e) => {
          if (wallModeRef.current) e.preventDefault();
        }}
        onMouseDown={(e) => {
          if (!wallModeRef.current) return;
          e.preventDefault();
          const action: 'paint' | 'erase' = e.button === 2 || wallEraseRef.current ? 'erase' : 'paint';
          draggingWallRef.current = action;
          paintWallAtEvent(e, action);
        }}
        onMouseMove={(e) => {
          if (wallModeRef.current && draggingWallRef.current) {
            paintWallAtEvent(e, draggingWallRef.current);
          }
        }}
        onMouseUp={() => {
          draggingWallRef.current = null;
        }}
        onMouseLeave={() => {
          draggingWallRef.current = null;
        }}
      />

      {/* Standby overlay when no video frame has arrived */}
      {!hasSignal && (
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-3 p-6">
          <div className="w-12 h-12 rounded-xl bg-white/[0.03] border border-white/[0.08] flex items-center justify-center text-slate-500">
            <Video className="w-5 h-5" />
          </div>
          <div className="text-center">
            <div className="pit-heading text-slate-300 tracking-[0.18em]">CAMERA STANDBY</div>
            <p className="text-xs text-slate-500 mt-1">
              Awaiting GigE vision stream — or press <span className="text-slate-300">Fight Video</span> to replay recorded match
            </p>
          </div>
        </div>
      )}

      {/* Top-Left Telemetry HUD Overlay */}
      <div className="pointer-events-none absolute top-2.5 left-2.5 flex flex-wrap items-center gap-1.5 z-20 max-w-[52%]">
        <div className="hud-chip">
          <span
            className={`w-2 h-2 rounded-full ${
              hasSignal
                ? fightVideoActive
                  ? 'bg-amber-400 animate-pulse'
                  : 'bg-emerald-400 animate-pulse'
                : 'bg-slate-600'
            }`}
          />
          <span className="font-semibold tracking-wider text-[10px] uppercase text-slate-200">
            {hasSignal ? (fightVideoActive ? 'REPLAY' : 'LIVE CAM') : 'STANDBY'}
          </span>
          {resolution && (
            <span className="pit-num text-[10px] text-slate-400 border-l border-white/10 pl-1.5">
              {resolution.w}×{resolution.h}
            </span>
          )}
        </div>

        {(captureFps > 0 || visionFps > 0) && (
          <div className="hud-chip pit-num text-[10.5px] text-slate-300 gap-1.5">
            <span>
              <span className="text-slate-500 mr-1">CAM</span>
              {captureFps.toFixed(0)}
            </span>
            <span className="text-white/15">|</span>
            <span>
              <span className="text-slate-500 mr-1">DET</span>
              {visionFps.toFixed(0)}
            </span>
            {latencyMs > 0 && (
              <>
                <span className="text-white/15">|</span>
                <span>
                  {latencyMs.toFixed(1)}
                  <span className="text-slate-500 ml-0.5">ms</span>
                </span>
              </>
            )}
          </div>
        )}

        <div className="hud-chip">
          <Crosshair
            className={`w-3 h-3 ${
              homographyLocked
                ? 'text-emerald-400'
                : clickCount > 0
                  ? 'text-amber-400'
                  : 'text-slate-500'
            }`}
          />
          <span
            className={`pit-num text-[10px] font-semibold uppercase tracking-wider ${
              homographyLocked
                ? 'text-emerald-300'
                : clickCount > 0
                  ? 'text-amber-300'
                  : 'text-slate-400'
            }`}
          >
            {clickCount > 0
              ? `CAL ${clickCount}/${mappingMode ? 4 : homogNeeded}`
              : homographyLocked
                ? 'HOMOG LOCKED'
                : 'UNCALIBRATED'}
          </span>
        </div>

        {savedKeepOutCount > 0 && !wallMode && (
          <div className="hud-chip border-red-500/30">
            <span className="w-1.5 h-1.5 rounded-sm bg-red-400" />
            <span className="pit-num text-[10px] font-semibold uppercase tracking-wider text-red-300">
              {savedKeepOutCount} WALL{savedKeepOutCount === 1 ? '' : 'S'}
            </span>
          </div>
        )}

        {frameSizeMismatch && (
          <div
            className="hud-chip border-amber-400/60 bg-amber-950/80"
            title={frameSizeMismatch.message}
          >
            <AlertTriangle className="w-3 h-3 text-amber-400 flex-shrink-0" />
            <span className="pit-num text-[10px] font-semibold uppercase tracking-wider text-amber-200">
              FRAME {frameSizeMismatch.actual[0]}×{frameSizeMismatch.actual[1]} ≠ MAP {frameSizeMismatch.expected[0]}×{frameSizeMismatch.expected[1]}
            </span>
          </div>
        )}
      </div>

      {/* Frame-size mismatch warning banner */}
      {frameSizeMismatch && !mappingMode && !wallMode && (
        <div className="pointer-events-none absolute top-11 left-2.5 right-2.5 flex justify-center z-20">
          <div className="inline-flex items-center gap-2 rounded-md bg-amber-950/90 backdrop-blur-md border border-amber-400/60 px-3 py-1.5 text-[11px] text-amber-100 shadow-lg">
            <AlertTriangle className="w-3.5 h-3.5 text-amber-400 flex-shrink-0" />
            <span className="pit-num font-medium">
              Homography size mismatch: live frame is {frameSizeMismatch.actual[0]}×{frameSizeMismatch.actual[1]} px, saved map expects {frameSizeMismatch.expected[0]}×{frameSizeMismatch.expected[1]} px — click Map Arena to recalibrate or restore camera ROI.
            </span>
          </div>
        </div>
      )}

      {/* Top-Right Interactive Controls */}
      <div className="absolute top-2.5 right-2.5 flex flex-wrap justify-end items-center gap-1.5 z-30">
        {!mappingMode && !wallMode && clickCount > 0 && (
          <button
            type="button"
            onClick={handleClearPoints}
            className="hud-btn text-amber-300 hover:text-amber-200"
            title="Clear pending calibration clicks"
          >
            <Trash2 className="w-3.5 h-3.5" />
            <span>Clear ({clickCount})</span>
          </button>
        )}

        {!mappingMode && !wallMode && homographyLocked && (
          <button
            type="button"
            onClick={handleResetHomog}
            className="hud-btn"
            title="Reset live arena homography calibration"
          >
            <RotateCcw className="w-3.5 h-3.5 text-slate-400" />
            <span className="hidden 2xl:inline">Reset Cal</span>
          </button>
        )}

        <button
          type="button"
          onClick={toggleMappingMode}
          className={`hud-btn ${mappingMode ? 'hud-btn-active' : ''}`}
          title="Click 4 arena corners on the video feed to set the floor mapping"
        >
          <Grid className="w-3.5 h-3.5" />
          <span>{mappingMode ? 'Done Map' : 'Map Arena'}</span>
        </button>

        <button
          type="button"
          onClick={toggleWallMode}
          className={`hud-btn ${wallMode ? 'hud-btn-danger' : ''}`}
          title="Click and drag on the arena grid to paint wall / keep-out zones for SafetyShield"
        >
          <Paintbrush className="w-3.5 h-3.5" />
          <span>{wallMode ? 'Done Walls' : 'Paint Walls'}</span>
        </button>

        <button
          type="button"
          onClick={() => link.send({ type: 'action', key: 'swap_btn_pressed' })}
          className={`hud-btn ${swapActive ? 'hud-btn-active' : ''}`}
          title="Swap Nemesis and Opponent detection tracks"
        >
          <ArrowLeftRight className="w-3.5 h-3.5" />
          <span className="hidden xl:inline">{swapActive ? 'Swapped' : 'Swap IDs'}</span>
        </button>

        <button
          type="button"
          onClick={() => link.send({ type: 'action', key: 'fight_video_btn_pressed' })}
          className={`hud-btn ${fightVideoActive ? 'hud-btn-active' : ''}`}
          title="Play recorded fight through the detector (click again to restart)"
        >
          <Film className="w-3.5 h-3.5" />
          <span className="hidden xl:inline">{fightVideoActive ? 'Restart' : 'Fight Video'}</span>
        </button>

        {onToggleExpand && (
          <button
            type="button"
            onClick={onToggleExpand}
            className="hud-btn px-2"
            title={expanded ? 'Exit fullscreen (Esc)' : 'Expand camera viewport'}
          >
            {expanded ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
          </button>
        )}
      </div>

      {/* Interactive Paint Walls Toolbar (Dec 4 SafetyShield keep-out painter) */}
      {wallMode && (
        <div
          className="absolute bottom-2.5 inset-x-2.5 flex flex-wrap items-center gap-2 rounded-lg bg-[#090C12]/90 backdrop-blur-md border border-red-500/45 px-3 py-1.5 text-[11px] text-slate-200 shadow-lg z-30"
          onClick={(e) => e.stopPropagation()}
        >
          <span className="pit-num text-red-300 font-medium">
            {hasLiveHomog
              ? `Drag paint · Right-click erase · ${wallCellCount} cell${wallCellCount === 1 ? '' : 's'}${
                  openSpanFt ? ` · Open ${openSpanFt.wFt.toFixed(0)}×${openSpanFt.hFt.toFixed(0)} ft` : ''
                }`
              : 'Map arena homography first to paint walls on floor grid'}
          </span>

          <label className="flex items-center gap-1.5 ml-auto text-slate-400">
            <span className="pit-label !text-[9.5px]">Subsquare</span>
            <select
              value={wallCellFt}
              onChange={(e) => {
                const ft = parseInt(e.target.value, 10) || 2;
                const { w: aw, h: ah } = arenaDimsRef.current;
                const liveBoxes = mergeWallCells(wallCellsRef.current, wallCellFtRef.current, aw, ah);
                setWallCellFt(ft);
                wallCellFtRef.current = ft;
                hydrateWallCells(ft, liveBoxes);
              }}
              className="rounded bg-[#0D111A] border border-white/15 px-1.5 py-0.5 text-[11px] text-slate-100 pit-num focus:outline-none focus:border-amber-400/60"
            >
              <option value={1}>1 ft (4×4 / tile)</option>
              <option value={2}>2 ft (2×2 / tile)</option>
              <option value={4}>4 ft (1×1 / tile)</option>
            </select>
          </label>

          <button
            type="button"
            onClick={() => setWallErase((e) => !e)}
            className={`hud-btn !py-0.5 ${wallErase ? 'hud-btn-active' : ''}`}
          >
            <Eraser className="w-3 h-3" />
            <span>{wallErase ? 'Eraser ON' : 'Erase'}</span>
          </button>

          <button
            type="button"
            onClick={() => {
              wallCellsRef.current = new Set();
              refreshWallMetrics(wallCellsRef.current, wallCellFtRef.current);
            }}
            className="hud-btn !py-0.5"
          >
            <Trash2 className="w-3 h-3" />
            <span>Clear</span>
          </button>

          <button
            type="button"
            onClick={saveWalls}
            className="inline-flex items-center gap-1.5 rounded-md px-2.5 py-0.5 text-[11px] font-semibold tracking-wide bg-red-500/90 hover:bg-red-400 text-white border border-red-300/60 transition-colors"
          >
            {wallsSavedFlash ? <Check className="w-3 h-3" /> : <Save className="w-3 h-3" />}
            <span>{wallsSavedFlash ? 'Saved' : 'Save Walls'}</span>
          </button>
        </div>
      )}

      {/* Interactive Map Arena Toolbar (Dec 4 4-corner arena homography editor) */}
      {mappingMode && (
        <div
          className="absolute bottom-2.5 inset-x-2.5 flex flex-wrap items-center gap-2 rounded-lg bg-[#090C12]/90 backdrop-blur-md border border-amber-500/45 px-3 py-1.5 text-[11px] text-slate-200 shadow-lg z-30"
          onClick={(e) => e.stopPropagation()}
        >
          <span className="pit-num text-amber-300 font-medium">
            {cornerPrompts[Math.min(localClickCount, 4)]}
          </span>

          <label className="flex items-center gap-1 ml-auto text-slate-400">
            <span className="pit-label !text-[9.5px]">W(ft)</span>
            <input
              type="number"
              min={1}
              step={1}
              value={arenaW}
              onChange={(e) => setArenaW(e.target.value)}
              className="w-14 rounded bg-[#0D111A] border border-white/15 px-1.5 py-0.5 text-[11px] text-slate-100 pit-num focus:outline-none focus:border-amber-400/60"
            />
          </label>

          <label className="flex items-center gap-1 text-slate-400">
            <span className="pit-label !text-[9.5px]">H(ft)</span>
            <input
              type="number"
              min={1}
              step={1}
              value={arenaH}
              onChange={(e) => setArenaH(e.target.value)}
              className="w-14 rounded bg-[#0D111A] border border-white/15 px-1.5 py-0.5 text-[11px] text-slate-100 pit-num focus:outline-none focus:border-amber-400/60"
            />
          </label>

          <label className="flex items-center gap-1.5 cursor-pointer text-slate-300">
            <input
              type="checkbox"
              checked={syncSim2Real}
              onChange={(e) => setSyncSim2Real(e.target.checked)}
              className="accent-amber-400 rounded"
            />
            <span className="text-[10.5px]">Sync SIM2REAL</span>
          </label>

          <button
            type="button"
            onClick={() => {
              homogPointsRef.current.pop();
              setLocalClickCount(homogPointsRef.current.length);
            }}
            className="hud-btn !py-0.5"
          >
            <Undo2 className="w-3 h-3" />
            <span>Undo</span>
          </button>

          <button
            type="button"
            onClick={() => {
              homogPointsRef.current.length = 0;
              setLocalClickCount(0);
            }}
            className="hud-btn !py-0.5"
          >
            <Trash2 className="w-3 h-3" />
            <span>Clear</span>
          </button>

          {localClickCount === 4 && (
            <button
              type="button"
              onClick={sendArena}
              className="inline-flex items-center gap-1 rounded-md px-2.5 py-0.5 text-[11px] font-semibold tracking-wide bg-amber-500 hover:bg-amber-400 text-slate-950 transition-colors"
            >
              <Check className="w-3 h-3" />
              <span>Apply</span>
            </button>
          )}
        </div>
      )}

      {/* Bottom HUD Strip: Detection Confidence & Calibration Hint (hidden during active editors) */}
      {!mappingMode && !wallMode && (
        <div className="pointer-events-none absolute bottom-2.5 inset-x-2.5 flex items-center justify-between gap-2 z-20">
          <div className="flex items-center gap-1.5">
            <div className="hud-chip">
              <span className="w-2 h-2 rounded-full bg-amber-400" />
              <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-300">NEM</span>
              <span className="pit-num text-[11px] font-semibold text-amber-300">
                {nemConf > 0 ? `${nemConf.toFixed(0)}%` : '--'}
              </span>
            </div>
            <div className="hud-chip">
              <span className="w-2 h-2 rounded-full bg-sky-400" />
              <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-300">OPP</span>
              <span className="pit-num text-[11px] font-semibold text-sky-300">
                {oppConf > 0 ? `${oppConf.toFixed(0)}%` : '--'}
              </span>
            </div>
          </div>

          <div className="hud-chip hidden sm:inline-flex text-[10px] text-slate-400">
            <span>
              {mappingMode
                ? `Click arena corners (${clickCount}/4)`
                : 'Use Map Arena or Paint Walls to edit floor calibration'}
            </span>
          </div>
        </div>
      )}
    </div>
  );

  if (expanded) {
    return (
      <div className="fixed inset-0 z-[9999] bg-[#06080D] flex flex-col p-2.5 gap-2">
        <div className="flex items-center justify-between px-2">
          <div className="flex items-center gap-2.5">
            <span className="w-2 h-2 rounded-full bg-amber-400" />
            <span className="pit-heading text-sm">NEMESIS // EXPANDED VISION VIEWPORT</span>
          </div>
          <span className="text-[11px] text-slate-500 pit-num">ESC to collapse</span>
        </div>
        <div className="flex-1 min-h-0 rounded-lg overflow-hidden border border-white/10">
          {viewport}
        </div>
      </div>
    );
  }

  return (
    <section className="pit-card h-full overflow-hidden min-h-0 relative">
      {viewport}
    </section>
  );
}
