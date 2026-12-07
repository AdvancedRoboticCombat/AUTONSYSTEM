// Draws one picture of the live feed: camera frame, robot outlines and labels,
// the distance between the robots, and calibration clicks.
import type { SegmentPolygon, Vec2, VisionMessage } from "@/lib/link";

export const HOMOG_POINT_COUNT = 12;

const SILVER = "#d9dce0";
const FONT = "'Share Tech Mono', ui-monospace, monospace";

const SIDES = {
  nemesis: { name: "NEMESIS", line: "#ffcc00", text: "#ffcc00", fill: "rgb(255 204 0 / 0.14)", below: true },
  opponent: { name: "OPPONENT", line: "#d2352c", text: "#e0453c", fill: "rgb(210 53 44 / 0.14)", below: false },
} as const;

export interface Scene {
  frame: ImageBitmap | null;
  /** null: nothing recent enough to draw */
  vision: VisionMessage | null;
  clicks: Vec2[];
  arc: Vec2[];
  /** shown over a picture that is no longer live */
  warning: string | null;
  /** size of labels and strokes relative to the panel drawing */
  k: number;
}

/** Where a w×h picture lands when fitted inside cw×ch. */
export function containRect(w: number, h: number, cw: number, ch: number) {
  const scale = Math.min(cw / w, ch / h);
  const dw = w * scale;
  const dh = h * scale;
  return { dx: (cw - dw) / 2, dy: (ch - dh) / 2, dw, dh };
}

function applyHomography(H: number[], x: number, y: number): Vec2 {
  const w = H[6] * x + H[7] * y + H[8];
  return { x: (H[0] * x + H[1] * y + H[2]) / w, y: (H[3] * x + H[4] * y + H[5]) / w };
}

function chip(ctx: CanvasRenderingContext2D, text: string, cx: number, cy: number, line: string, ink: string, k: number,
  cw: number, ch: number) {
  ctx.font = `${12 * k}px ${FONT}`;
  const w = ctx.measureText(text).width + 16 * k;
  const h = 22 * k;
  const x = Math.max(2, Math.min(cw - w - 2, cx - w / 2));
  const y = Math.max(2, Math.min(ch - h - 2, cy - h / 2));
  ctx.fillStyle = "rgb(5 5 6 / 0.78)";
  ctx.fillRect(x, y, w, h);
  ctx.globalAlpha = 0.7;
  ctx.strokeStyle = line;
  ctx.lineWidth = k;
  ctx.strokeRect(x, y, w, h);
  ctx.globalAlpha = 1;
  ctx.fillStyle = ink;
  ctx.textBaseline = "middle";
  ctx.fillText(text, x + 8 * k, y + h / 2 + 0.5 * k);
  ctx.textBaseline = "alphabetic";
}

/** Outline with a soft halo: two strokes, much cheaper than a canvas shadow. */
function outline(ctx: CanvasRenderingContext2D, points: Vec2[], line: string, fill: string, k: number) {
  ctx.beginPath();
  points.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
  ctx.closePath();
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.lineJoin = "round";
  ctx.strokeStyle = line;
  ctx.globalAlpha = 0.2;
  ctx.lineWidth = 8 * k;
  ctx.stroke();
  ctx.globalAlpha = 1;
  ctx.lineWidth = 2 * k;
  ctx.stroke();
}

function crosshair(ctx: CanvasRenderingContext2D, p: Vec2, label: string, k: number) {
  const size = 8 * k;
  ctx.strokeStyle = SILVER;
  ctx.lineWidth = 1.5 * k;
  ctx.beginPath();
  ctx.moveTo(p.x - size, p.y);
  ctx.lineTo(p.x + size, p.y);
  ctx.moveTo(p.x, p.y - size);
  ctx.lineTo(p.x, p.y + size);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(p.x, p.y, 4 * k, 0, Math.PI * 2);
  ctx.stroke();
  ctx.font = `${11 * k}px ${FONT}`;
  ctx.fillStyle = "rgb(5 5 6 / 0.78)";
  ctx.fillRect(p.x + 9 * k, p.y - 15 * k, ctx.measureText(label).width + 6 * k, 14 * k);
  ctx.fillStyle = SILVER;
  ctx.fillText(label, p.x + 12 * k, p.y - 4 * k);
}

export function drawFeed(ctx: CanvasRenderingContext2D, cw: number, ch: number, scene: Scene) {
  const { frame, vision, clicks, arc, warning, k } = scene;
  ctx.clearRect(0, 0, cw, ch);

  if (!frame) {
    ctx.font = `${14 * k}px ${FONT}`;
    ctx.fillStyle = "#d2352c";
    ctx.fillText("NO SIGNAL  //  waiting for camera stream", 56 * k, 56 * k);
    return;
  }

  const r = containRect(frame.width, frame.height, cw, ch);
  ctx.drawImage(frame, r.dx, r.dy, r.dw, r.dh);

  if (vision && vision.detW > 0) {
    // camera pixels (what the backend speaks) -> canvas
    const scale = r.dw / vision.detW;
    const at = (x: number, y: number): Vec2 => ({ x: r.dx + x * scale, y: r.dy + y * scale });
    const found = (["nemesis", "opponent"] as const).map((who) => {
      const centroid = vision[who];
      const segment: SegmentPolygon | null = who === "nemesis" ? vision.nemesisSegment : vision.opponentSegment;
      return {
        who,
        centre: centroid ? at(centroid.cx, centroid.cy) : null,
        points: segment && segment.length >= 3 ? segment.map(([x, y]) => at(x, y)) : null,
        confidence: who === "nemesis" ? vision.nemesisConf : vision.opponentConf,
      };
    });

    const [nem, opp] = found;
    if (nem.centre && opp.centre) {
      ctx.setLineDash([6 * k, 5 * k]);
      ctx.strokeStyle = "rgb(217 220 224 / 0.85)";
      ctx.lineWidth = 1.2 * k;
      ctx.beginPath();
      ctx.moveTo(nem.centre.x, nem.centre.y);
      ctx.lineTo(opp.centre.x, opp.centre.y);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    for (const robot of found) {
      const side = SIDES[robot.who];
      if (robot.points) outline(ctx, robot.points, side.line, side.fill, k);
      if (!robot.centre) continue;
      ctx.fillStyle = side.line;
      ctx.beginPath();
      ctx.arc(robot.centre.x, robot.centre.y, 3.5 * k, 0, Math.PI * 2);
      ctx.fill();
    }

    for (const robot of found) {
      if (!robot.centre) continue;
      const side = SIDES[robot.who];
      const ys = robot.points ? robot.points.map((p) => p.y) : [robot.centre.y - 20 * k, robot.centre.y + 20 * k];
      const y = side.below ? Math.max(...ys) + 23 * k : Math.min(...ys) - 25 * k;
      const label = robot.confidence == null ? `${side.name} · coasting` : `${side.name} ${robot.confidence.toFixed(2)}`;
      chip(ctx, label, robot.centre.x, y, side.line, side.text, k, cw, ch);
    }

    if (nem.centre && opp.centre && vision.distanceFt != null) {
      chip(ctx, `${vision.distanceFt.toFixed(1)} FT`, (nem.centre.x + opp.centre.x) / 2 + 45 * k,
        (nem.centre.y + opp.centre.y) / 2, SILVER, SILVER, k, cw, ch);
    }

    // The policy's predicted path (arena coordinates)
    if (vision.invHomog && arc.length >= 2) {
      const H = vision.invHomog;
      ctx.beginPath();
      arc.forEach((p, i) => {
        const pixel = applyHomography(H, p.x, p.y);
        const c = at(pixel.x, pixel.y);
        if (i) ctx.lineTo(c.x, c.y);
        else ctx.moveTo(c.x, c.y);
      });
      ctx.strokeStyle = "rgb(217 220 224 / 0.7)";
      ctx.lineWidth = 2 * k;
      ctx.stroke();
    }

    clicks.forEach((p, i) => crosshair(ctx, at(p.x, p.y), `H${i + 1}`, k));
  }

  if (warning) {
    chip(ctx, warning, cw / 2, 66 * k, "#d2352c", "#e0453c", k * 1.2, cw, ch);
  }
}
