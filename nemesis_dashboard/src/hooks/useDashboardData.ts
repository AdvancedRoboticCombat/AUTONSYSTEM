import { useState, useEffect, useCallback } from 'react';
import { link } from '@/lib/link';
import { DashboardState } from '@/types/dashboard';

const INITIAL_DATA: DashboardState = {
  systemHealth: {
    vision: { fps: 0, captureFps: 0, latencyMs: 0, nemConfidence: 0, oppConfidence: 0, track: 'ok' },
    path: { validity: true },
  },
  health: {
    rosConnected: false,
    visionMethod: 'none',
    cameraActive: false,
    fightVideoActive: false,
    homographyReady: false,
    homographyClicks: 0,
    homographyNeeded: 4,
    calibrationMode: false,
    swapActive: false,
    arenaWidthFt: 48,
    arenaHeightFt: 48,
    arenaImageSize: null,
    frameSize: null,
    frameSizeMismatch: null,
    keepOut: [],
    keepOutCount: 0,
    imuStatus: 'offline',
    motorsStatus: 'offline',
    controlStatus: 'offline',
  },
  imu: {
    rotation: 0,
    track: 0,
    linSpeed: 0,
    connected: false,
    status: 'offline',
    yawDeg: null,
    pitchDeg: null,
    rollDeg: null,
    gyroRad: null,
    gyroDeg: null,
    accel: null,
    accelNorm: null,
    hz: 0,
    packetCount: 0,
    timestamp: null,
    ageSec: null,
  },
  motors: {
    connected: false,
    status: 'offline',
    hz: 0,
    timestamp: null,
    ageSec: null,
    items: [],
  },
  control: {
    connected: false,
    status: 'offline',
    left: null,
    right: null,
    blade: null,
    arm: null,
    hz: 0,
    timestamp: null,
    ageSec: null,
    source: 'idle',
  },
  telemetry: {
    driveL: { escVolt: 0, escCurr: 0, escTemp: 0, motorRPM: 0 },
    driveR: { escVolt: 0, escCurr: 0, escTemp: 0, motorRPM: 0 },
    arm: { escVolt: 0, escCurr: 0, escTemp: 0, motorRPM: 0 },
    weapon: { escVolt: 0, escCurr: 0, escTemp: 0, motorRPM: 0 },
  },
  controls: { vision: [0, 0, 0], path: [0, 0] },
  machineCondition: { motors: [], wheels: [] },
  calculations: {
    WheelSlip: { odometrySpeed: 0, absVelDiff: 0 },
    weapon: { kineticEnergy: 0, kineticETransfer: 0 },
  },
  motorAlerts: {
    weapon_motor: false,
    weapon_esc: false,
    arm_motor: false,
    arm_esc: false,
    leftWheel_motor: false,
    leftWheel_esc: false,
    rightWheel_motor: false,
    rightWheel_esc: false,
  },
  override: false,
};

export const useDashboardData = () => {
  const [data, setData] = useState<DashboardState>(INITIAL_DATA);
  const [isConnected, setIsConnected] = useState(false);

  useEffect(() => {
    setIsConnected(link.connected);
    const offs = [
      link.on('open', () => setIsConnected(true)),
      link.on('close', () => setIsConnected(false)),
      link.on('state', (newData) => setData((prev) => ({ ...prev, ...newData }))),
    ];
    return () => offs.forEach((off) => off());
  }, []);

  // Explicit state request (not toggle), matching backend safety contract
  const manual = !!data.override;
  const handleOverride = useCallback(() => {
    link.send({ type: 'override', manual: !manual });
  }, [manual]);

  const setOverride = useCallback((nextManual: boolean) => {
    link.send({ type: 'override', manual: nextManual });
  }, []);

  return { data, handleOverride, setOverride, isConnected };
};
