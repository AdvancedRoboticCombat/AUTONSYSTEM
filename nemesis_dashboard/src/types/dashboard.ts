// The "state" message of the backend (nemesis_dashboard/backend/state.py and
// derived.py). null means "not known": the page shows a dash, never a made-up 0.

export type Authority = "autonomous" | "manual" | "waiting" | "silent";

export interface VisionStats {
  fps: number | null;
  /** camera frames per second */
  captureFps: number | null;
  /** ms from grabbing a frame to publishing positions */
  latencyMs: number | null;
  /** ms the detector took */
  inferMs: number | null;
  /** 0..100; 0 = not found in the newest frame */
  nemConfidence: number;
  oppConfidence: number;
}

export interface Fix {
  /** ms since the detector last found this robot */
  ageMs: number | null;
  state: "real" | "coasting" | "lost" | "stale" | "none";
}

export interface Engagement {
  distanceFt: number | null;
  /** negative: the gap is opening */
  closingFtS: number | null;
  ttcS: number | null;
  /** where the opponent is off our nose, 0..180 */
  bearingDeg: number | null;
  bearingSide: "L" | "R" | null;
}

export interface Kinematics {
  nemSpeedFtS: number | null;
  oppSpeedFtS: number | null;
  wallFt: number | null;
  /** side of the camera picture */
  wallSide: "W" | "E" | "N" | "S" | null;
}

export type Direction = [number, number];

export interface Arena {
  widthFt: number;
  heightFt: number;
  nemesis: { x: number; y: number } | null;
  opponent: { x: number; y: number } | null;
  /** our heading, atan2(dy, dx) in arena coordinates */
  headingRad: number | null;
  /** picture direction (y down) of arena +x and +y; null without a floor mapping */
  axes: { x: Direction; y: Direction } | null;
}

export type EscGroup = "driveL" | "driveR" | "arm" | "weapon";

export interface EscReading {
  volt: number | null;
  curr: number | null;
  temp: number | null;
  rpm: number | null;
  silent: { what: "ESC" | "motor"; s: number } | null;
  heard: boolean;
}

export type PartKey =
  | "weapon_motor" | "weapon_esc"
  | "arm_motor" | "arm_esc"
  | "leftWheel_motor" | "leftWheel_esc"
  | "rightWheel_motor" | "rightWheel_esc";

/** ok: reporting; silent: reported once and stopped; none: never reported */
export type PartStatus = "ok" | "silent" | "none";

export interface Imu {
  /** counter-clockwise positive, from the IMU's own zero */
  yawDeg: number | null;
  yawRateDegS: number | null;
  hz: number;
  ageS: number | null;
}

/** /control/channels, each -1..1 */
export interface Commands {
  left: number | null;
  right: number | null;
  blade: number | null;
  arm: number | null;
  hz: number;
}

export interface Weapon {
  energyJ: number | null;
  /** energy given away in the last hit */
  transferJ: number | null;
}

export interface Fight {
  clockS: number | null;
  swingsLeft: number | null;
  swingsTotal: number | null;
  weaponEnabled: boolean | null;
  /** arena direction of the BattleBox's band wall */
  bandDir: Direction | null;
}

export interface DashboardState {
  /** true = manual (driver) control. Mirrors /nemesis/override. */
  override: boolean;
  authority: Authority;
  authorityNote: string;
  floorMap: boolean;
  vision: VisionStats;
  fixes: { nemesis: Fix; opponent: Fix };
  engagement: Engagement;
  kinematics: Kinematics;
  arena: Arena;
  telemetry: Record<EscGroup, EscReading>;
  parts: Record<PartKey, PartStatus>;
  imu: Imu;
  commands: Commands;
  weapon: Weapon;
  fight: Fight;
}

const NO_ESC: EscReading = { volt: null, curr: null, temp: null, rpm: null, silent: null, heard: false };

/** What is known before the backend has said anything. */
export const EMPTY_STATE: DashboardState = {
  override: false,
  authority: "waiting",
  authorityNote: "",
  floorMap: false,
  vision: { fps: null, captureFps: null, latencyMs: null, inferMs: null, nemConfidence: 0, oppConfidence: 0 },
  fixes: { nemesis: { ageMs: null, state: "none" }, opponent: { ageMs: null, state: "none" } },
  engagement: { distanceFt: null, closingFtS: null, ttcS: null, bearingDeg: null, bearingSide: null },
  kinematics: { nemSpeedFtS: null, oppSpeedFtS: null, wallFt: null, wallSide: null },
  arena: { widthFt: 48, heightFt: 48, nemesis: null, opponent: null, headingRad: null, axes: null },
  telemetry: { driveL: NO_ESC, driveR: NO_ESC, arm: NO_ESC, weapon: NO_ESC },
  parts: {
    weapon_motor: "none", weapon_esc: "none", arm_motor: "none", arm_esc: "none",
    leftWheel_motor: "none", leftWheel_esc: "none", rightWheel_motor: "none", rightWheel_esc: "none",
  },
  imu: { yawDeg: null, yawRateDegS: null, hz: 0, ageS: null },
  commands: { left: null, right: null, blade: null, arm: null, hz: 0 },
  weapon: { energyJ: null, transferJ: null },
  fight: { clockS: null, swingsLeft: null, swingsTotal: null, weaponEnabled: null, bandDir: null },
};
