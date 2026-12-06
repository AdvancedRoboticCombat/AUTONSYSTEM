// ROS2-compatible type definitions for live Nemesis dashboard telemetry

export type HealthStatus = 'ok' | 'warning' | 'critical' | 'degraded';
export type StreamStatus = 'live' | 'stale' | 'offline' | 'no_can';
export type KeepOutBox = [number, number, number, number]; // [x0, x1, y0, y1] in arena feet

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface SystemHealth {
  vision: {
    fps: number;
    /** camera frames per second, and ms from grabbing a frame to publishing positions */
    captureFps?: number;
    latencyMs?: number;
    nemConfidence: number;
    oppConfidence: number;
    track: HealthStatus;
  };
  path: {
    validity: boolean;
  };
}

export interface FrameSizeMismatch {
  expected: [number, number];
  actual: [number, number];
  message: string;
}

export interface HealthSummary {
  rosConnected: boolean;
  visionMethod: string;
  cameraActive: boolean;
  fightVideoActive: boolean;
  homographyReady: boolean;
  homographyClicks: number;
  homographyNeeded: number;
  calibrationMode?: boolean;
  swapActive: boolean;
  arenaWidthFt?: number;
  arenaHeightFt?: number;
  arenaImageSize?: [number, number] | null;
  frameSize?: [number, number] | null;
  frameSizeMismatch?: FrameSizeMismatch | null;
  keepOut?: KeepOutBox[];
  keepOutCount?: number;
  imuStatus: StreamStatus;
  motorsStatus: StreamStatus;
  controlStatus: StreamStatus;
}

export interface IMUData {
  /** legacy fields preserved for compatibility */
  rotation: number;
  track: number;
  linSpeed: number;
  /** live /nemesis/imu telemetry fields */
  connected?: boolean;
  status?: StreamStatus;
  yawDeg?: number | null;
  pitchDeg?: number | null;
  rollDeg?: number | null;
  gyroRad?: Vec3 | null;
  gyroDeg?: Vec3 | null;
  accel?: Vec3 | null;
  accelNorm?: number | null;
  hz?: number;
  packetCount?: number;
  timestamp?: number | null;
  ageSec?: number | null;
}

export interface MotorErpmItem {
  canId: number;
  erpm: number;
}

export interface MotorsTelemetry {
  connected: boolean;
  status: StreamStatus;
  hz: number;
  timestamp: number | null;
  ageSec: number | null;
  items: MotorErpmItem[];
}

export interface ControlTelemetry {
  connected: boolean;
  status: StreamStatus;
  left: number | null;
  right: number | null;
  blade: number | null;
  arm: number | null;
  hz: number;
  timestamp: number | null;
  ageSec: number | null;
  source: 'manual' | 'policy' | 'idle';
}

export interface TelemetryData {
  driveL: {
    escVolt: number;
    escCurr: number;
    escTemp: number;
    motorRPM: number;
  };
  driveR: {
    escVolt: number;
    escCurr: number;
    escTemp: number;
    motorRPM: number;
  };
  arm: {
    escVolt: number;
    escCurr: number;
    escTemp: number;
    motorRPM: number;
  };
  weapon: {
    escVolt: number;
    escCurr: number;
    escTemp: number;
    motorRPM: number;
  };
}

export interface ControlBars {
  vision: number[];
  path: number[];
}

export interface MotorStatus {
  id: number;
  status: HealthStatus;
}

export interface WheelStatus {
  position: 'top-left' | 'top-right' | 'bottom-left' | 'bottom-right';
  status: HealthStatus;
}

export interface MachineCondition {
  motors: MotorStatus[];
  wheels: WheelStatus[];
}

export interface Calculations {
  WheelSlip: {
    odometrySpeed: number;
    absVelDiff: number;
  };
  weapon: {
    kineticEnergy: number;
    kineticETransfer: number;
  };
}

export interface MotorAlerts {
  weapon_motor: boolean;
  weapon_esc: boolean;
  arm_motor: boolean;
  arm_esc: boolean;
  leftWheel_motor: boolean;
  leftWheel_esc: boolean;
  rightWheel_motor: boolean;
  rightWheel_esc: boolean;
}

export interface DashboardState {
  systemHealth: SystemHealth;
  health?: HealthSummary;
  imu: IMUData;
  motors?: MotorsTelemetry;
  control?: ControlTelemetry;
  telemetry: TelemetryData;
  controls: ControlBars;
  machineCondition: MachineCondition;
  calculations: Calculations;
  motorAlerts: MotorAlerts;
  /** true = manual (driver) control, false = autonomous. Mirrors /nemesis/override. */
  override?: boolean;
  liveStreamUrl?: string;
}
