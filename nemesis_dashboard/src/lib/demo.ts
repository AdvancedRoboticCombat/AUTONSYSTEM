// Made-up data for working on the page without a camera, robot or backend
// (/?demo moves, /?demo=still holds the values of the approved design). It has
// the interface of the live link and sends nothing anywhere.
import { Emitter } from "@/lib/emitter";
import type { ClientMessage, DashboardLink, Events, SegmentPolygon, VisionMessage } from "@/lib/link";
import { DashboardState, EscReading } from "@/types/dashboard";

const W = 1280;
const H = 960;
const FRAME_MS = 33;

type Point = [number, number];

const ROBOTS = {
  nemesis: {
    centre: [484, 638] as Point,
    outline: [[418, 585], [530, 570], [564, 627], [547, 690], [442, 705], [406, 650]] as Point[],
    arena: { x: 6, y: 30 },
  },
  opponent: {
    centre: [782, 437] as Point,
    outline: [[730, 396], [821, 388], [848, 435], [829, 479], [744, 484], [719, 444]] as Point[],
    arena: { x: 14, y: 20.6 },
  },
};

const esc = (volt: number, curr: number, temp: number, rpm: number): EscReading =>
  ({ volt, curr, temp, rpm, silent: null, heard: true });

export class DemoLink extends Emitter<Events> implements DashboardLink {
  readonly connected = true;
  private manual = false;
  private swapped = false;
  private readonly started = performance.now();
  private frameTimer = 0;
  private readonly canvas = document.createElement("canvas");

  constructor(private readonly still: boolean) {
    super();
    this.canvas.width = W;
    this.canvas.height = H;
    window.setTimeout(() => {
      this.emit("open", undefined);
      this.publish();
      this.sendFrame();
    }, 50);
    window.setInterval(() => this.publish(), 100);
  }

  send(message: ClientMessage) {
    if (message.type === "ready") {
      window.clearTimeout(this.frameTimer);
      this.frameTimer = window.setTimeout(() => this.sendFrame(), FRAME_MS);
    } else if (message.type === "override") {
      this.manual = message.manual;
      this.publish();
    } else if (message.type === "action" && message.key === "swap_btn_pressed") {
      this.swapped = !this.swapped;
      this.publish();
    }
  }

  /** How far each robot has moved from its design position, camera pixels. */
  private drift(): { nemesis: Point; opponent: Point } {
    const t = this.still ? 0 : (performance.now() - this.started) / 1000;
    return {
      nemesis: [90 * Math.sin(0.7 * t), 40 * Math.sin(0.5 * t)],
      opponent: [-120 * Math.sin(0.5 * t), 90 * Math.sin(0.8 * t)],
    };
  }

  private publish() {
    const state = this.state();
    this.emit("state", state);
    const drift = this.drift();
    const place = (who: "nemesis" | "opponent", at: "nemesis" | "opponent") => ({
      centre: { cx: ROBOTS[at].centre[0] + drift[at][0], cy: ROBOTS[at].centre[1] + drift[at][1] },
      outline: ROBOTS[at].outline.map(([x, y]) => [x + drift[at][0], y + drift[at][1]]) as SegmentPolygon,
      confidence: who === "nemesis" ? 0.94 : 0.88,
    });
    const nem = place("nemesis", this.swapped ? "opponent" : "nemesis");
    const opp = place("opponent", this.swapped ? "nemesis" : "opponent");
    const vision: VisionMessage = {
      detW: W,
      detH: H,
      nemesis: nem.centre,
      opponent: opp.centre,
      nemesisSegment: nem.outline,
      opponentSegment: opp.outline,
      nemesisConf: nem.confidence,
      opponentConf: opp.confidence,
      distanceFt: state.engagement.distanceFt,
      nemesisHomog: null,
      opponentHomog: null,
      invHomog: null,
    };
    this.emit("vision", vision);
  }

  private state(): DashboardState {
    const drift = this.drift();
    const arena = (who: "nemesis" | "opponent") => ({
      x: ROBOTS[who].arena.x + drift[who][0] / 25,
      y: ROBOTS[who].arena.y + drift[who][1] / 25,
    });
    const nem = arena(this.swapped ? "opponent" : "nemesis");
    const opp = arena(this.swapped ? "nemesis" : "opponent");
    const distance = Math.round(Math.hypot(opp.x - nem.x, opp.y - nem.y) * 10) / 10;
    return {
      override: this.manual,
      authority: this.manual ? "manual" : "autonomous",
      authorityNote: this.manual ? "driver has the robot" : "policy has the robot",
      floorMap: true,
      vision: { fps: 62, captureFps: 70, latencyMs: 18, inferMs: 9.8, nemConfidence: 94, oppConfidence: 88 },
      fixes: { nemesis: { ageMs: 33, state: "real" }, opponent: { ageMs: 33, state: "real" } },
      engagement: { distanceFt: distance, closingFtS: 6.1, ttcS: Math.round((distance / 6.1) * 10) / 10, bearingDeg: 34, bearingSide: "L" },
      kinematics: { nemSpeedFtS: 8.7, oppSpeedFtS: 11.2, wallFt: 6.0, wallSide: "W" },
      arena: { widthFt: 48, heightFt: 48, nemesis: nem, opponent: opp, headingRad: -0.27, axes: { x: [1, 0], y: [0, 1] } },
      telemetry: {
        driveL: esc(22.4, 18.2, 41, 6850),
        driveR: esc(22.4, 17.6, 43, 6720),
        arm: { volt: null, curr: null, temp: null, rpm: null, silent: { what: "ESC", s: 3.2 }, heard: true },
        weapon: esc(22.1, 61.5, 52, 8200),
      },
      parts: {
        weapon_motor: "ok", weapon_esc: "ok", arm_motor: "ok", arm_esc: "silent",
        leftWheel_motor: "ok", leftWheel_esc: "ok", rightWheel_motor: "ok", rightWheel_esc: "ok",
      },
      imu: { yawDeg: 312.4, yawRateDegS: -42, hz: 48, ageS: 0 },
      commands: { left: 0.62, right: 0.18, blade: 1, arm: 0, hz: 33 },
      weapon: { energyJ: 4600, transferJ: 1200 },
      fight: { clockS: 134, swingsLeft: 3, swingsTotal: 5, weaponEnabled: true, bandDir: [-1, 0] },
    };
  }

  /** A drawn stand-in for the camera picture. */
  private sendFrame() {
    const ctx = this.canvas.getContext("2d");
    if (!ctx) return;
    ctx.fillStyle = "#050506";
    ctx.fillRect(0, 0, W, H);
    const floor = (u: number, v: number): Point => [213 - 179 * v + u * (850 + 362 * v), 67 + 891 * v];
    const quad = (points: Point[], fill: string) => {
      ctx.beginPath();
      points.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
    };
    quad([floor(0, 0), floor(1, 0), floor(1, 1), floor(0, 1)], "#141518");
    quad([[535, 387], [638, 387], [638, 531], [535, 531]], "#18202b");
    quad([[638, 387], [740, 387], [746, 531], [638, 531]], "#231d17");
    quad([[117, 780], [330, 780], [310, 931], [89, 931]], "#12181f");
    quad([[966, 780], [1160, 780], [1194, 931], [990, 931]], "#1b1612");
    ctx.fillStyle = "#34373d";
    for (let i = 1; i < 12; i++) {
      for (let j = 1; j < 12; j++) {
        const [x, y] = floor(i / 12, j / 12);
        ctx.fillRect(x - 1.5, y - 1.5, 3, 3);
      }
    }
    this.canvas.toBlob(
      (blob) => blob?.arrayBuffer().then((data) => {
        this.emit("frame", data);
        // As the backend does: send again if nobody says "ready"
        window.clearTimeout(this.frameTimer);
        this.frameTimer = window.setTimeout(() => this.sendFrame(), 2000);
      }),
      "image/jpeg",
      0.9,
    );
  }
}
