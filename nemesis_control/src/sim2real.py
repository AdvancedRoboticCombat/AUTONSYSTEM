"""
Converts /control/channels to PPM for the Radiomaster Zorro's trainer port.

    channel 1, 2   left and right tread, always (drive only by default; human
                   controls all weapon functions)
    channel 3, 4   blade (-1 stopped -> 1000 us .. +1 full -> 2000 us) and arm
                   motor (+1 forward, -1 back, 0 no torque), ONLY enabled when
                   NEMESIS_PPM_WEAPON=true (the launch file's weapon:=true).
                   Otherwise CH3 is unconditionally locked to 1000 us (stopped)
                   and CH4 to 1500 us (neutral) from startup on every tick.

With no fresh command (see control_listener.STALE_SEC) or on any non-finite
command, the treads and the arm go to centre (1500 us) and the blade to stopped
(1000 us).

Which transmitter input each PPM channel drives is set on the Zorro (its
trainer channel mapping). Check the blade and arm mapping with the weapon
disconnected before switching weapon output on.
"""

# ────────────────────────────────────────────────────────────────────────────
# ── Imports ─────────────────────────────────────────────────────────────────

import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Tuple

import numpy as np

# ── Configuration ───────────────────────────────────────────────────────────

SAMPLE_HZ       = 44100     # Hz — standard audio sample rate
NUM_CHANNELS    = 8         # PPM carries 8 channels
FRAME_US        = 22500     # Total PPM frame length in microseconds (~22.5 ms)
PULSE_US        = 300       # PPM pulse length in microseconds
BLOCKSIZE       = 512       # Audio buffer size in samples (~11.6 ms)

HIGH_SAMPLE_VAL = 1.0       # High audio samples correspond to pulse
LOW_SAMPLE_VAL  = -1.0      # Low audio samples correspond to gap

NEUTRAL_US       = 1500     # Centre stick / zero drive / arm idle
BLADE_STOPPED_US = 1000     # Blade throttle fully off (-1.0)
WEAPON           = os.environ.get("NEMESIS_PPM_WEAPON", "").lower() in ("1", "true", "yes")

# Optional drive mixer written by SIM2REAL/self_calibrate.py.
# Maps logical (wL, wR) -> thr = 0.5*(wL+wR), turn = 0.5*(wR-wL) ->
#   ch1 = thr * FWD_VEC[0] + turn * TURN_VEC[0]
#   ch2 = thr * FWD_VEC[1] + turn * TURN_VEC[1]
# Default FWD_VEC=(+1, +1), TURN_VEC=(-1, +1) is exact identity (ch1=wL, ch2=wR).
_TREAD_CAL_PATH = Path(__file__).resolve().parent.parent / "tread_calibration.json"
FWD_VEC: Tuple[float, float] = (1.0, 1.0)
TURN_VEC: Tuple[float, float] = (-1.0, 1.0)
_CAL_DESC = ""
if _TREAD_CAL_PATH.is_file():
    try:
        _cal = json.loads(_TREAD_CAL_PATH.read_text(encoding="utf-8"))
        if "fwd_vec" in _cal and "turn_vec" in _cal:
            FWD_VEC = (float(_cal["fwd_vec"][0]), float(_cal["fwd_vec"][1]))
            TURN_VEC = (float(_cal["turn_vec"][0]), float(_cal["turn_vec"][1]))
            _CAL_DESC = f"mode={_cal.get('mode', 'custom')} fwd={FWD_VEC} turn={TURN_VEC}"
        else:
            _swap = bool(_cal.get("swap_lr", False))
            _ls = -1.0 if float(_cal.get("left_sign", 1.0)) < 0 else 1.0
            _rs = -1.0 if float(_cal.get("right_sign", 1.0)) < 0 else 1.0
            FWD_VEC = (_rs, _ls) if _swap else (_ls, _rs)
            TURN_VEC = (_rs, -_ls) if _swap else (-_ls, _rs)
            _CAL_DESC = f"swap_lr={_swap} L={_ls:+.0f} R={_rs:+.0f}"
    except Exception as _exc:
        print(f"WARN: could not load {_TREAD_CAL_PATH}: {_exc}", flush=True)

FULL_QUEUE_SLEEP_TIME    = 0.002  # Condition wait timeout when queue is full (s)
FULL_QUEUE_SAMPLES_COUNT = 2      # Max buffered PPM frames (~25-45 ms total lag)


# ── Calculated Constants (Automatically updated by configuration) ───────────

SAMPLES_PER_US             = SAMPLE_HZ / 1_000_000
NUM_HIGH_SAMPLES_PER_PULSE = round(PULSE_US * SAMPLES_PER_US)   # 13
FRAME_SAMPLES              = round(FRAME_US * SAMPLES_PER_US)   # ~992
MAX_QUEUED_SAMPLES         = FULL_QUEUE_SAMPLES_COUNT * FRAME_SAMPLES
LOW_WATER_SAMPLES          = max(BLOCKSIZE, (FULL_QUEUE_SAMPLES_COUNT - 1) * FRAME_SAMPLES)
HIGH_PULSE_SAMPLES         = np.full(NUM_HIGH_SAMPLES_PER_PULSE, HIGH_SAMPLE_VAL, dtype=np.float32)


# ── Shared Channel State ────────────────────────────────────────────────────

# Initialize all channels to neutral and CH3 (blade) to STOPPED before any
# PPM frame can be generated.
channels_us = [NEUTRAL_US] * NUM_CHANNELS
channels_us[2] = BLADE_STOPPED_US
channels_lock = threading.Lock()


def float_to_us(v, default_us: int = NEUTRAL_US) -> int:
    """Convert normalized float [-1, 1] to PPM microseconds [1000, 2000].

    Non-finite values (NaN/Inf), None, and bad types ALWAYS return ``default_us``
    (1500 us neutral for treads/arm, 1000 us stopped for blade) — never full reverse
    (1000 us) on drive treads.
    """
    if v is None:
        return default_us
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return default_us
    if not math.isfinite(fv):
        return default_us
    fv = min(max(-1.0, fv), 1.0)
    return round(500 * fv + 1500)


def mix_treads(
    wL: float,
    wR: float,
    fwd_vec: Tuple[float, float] = FWD_VEC,
    turn_vec: Tuple[float, float] = TURN_VEC,
) -> Tuple[float, float]:
    """Apply calibrated tread_calibration.json mixer (identity by default)."""
    thr = 0.5 * (wL + wR)
    turn = 0.5 * (wR - wL)
    out_1 = max(-1.0, min(1.0, thr * fwd_vec[0] + turn * turn_vec[0]))
    out_2 = max(-1.0, min(1.0, thr * fwd_vec[1] + turn * turn_vec[1]))
    return out_1, out_2


def safe_channels_us(
    wL,
    wR,
    blade,
    arm,
    *,
    weapon_enabled: bool = False,
    fwd_vec: Tuple[float, float] = FWD_VEC,
    turn_vec: Tuple[float, float] = TURN_VEC,
    num_channels: int = NUM_CHANNELS,
) -> list:
    """Map normalized [wL, wR, blade, arm] into a full safe PPM microsecond vector.

    Failsafe guarantees:
      - Timed-out / absent command (wL or wR is None) -> treads 1500, blade 1000, arm 1500.
      - Any non-finite tread or calibration value (NaN / Inf) -> full neutral stop
        (never a 1-tread spin or full-reverse glitch).
      - Blade channel (index 2) is ALWAYS 1000 us (BLADE_STOPPED_US) at boot, when
        weapon_enabled is False, when timed out, or if blade value is non-finite.
      - Channels 5..num_channels stay at 1500 us neutral.
    """
    out = [NEUTRAL_US] * num_channels
    if num_channels > 2:
        out[2] = BLADE_STOPPED_US

    if wL is None or wR is None:
        return out
    try:
        fl = float(wL)
        fr = float(wR)
        cal_vals = (float(fwd_vec[0]), float(fwd_vec[1]), float(turn_vec[0]), float(turn_vec[1]))
    except (TypeError, ValueError, IndexError):
        return out
    if not (math.isfinite(fl) and math.isfinite(fr) and all(math.isfinite(c) for c in cal_vals)):
        return out

    out_1, out_2 = mix_treads(fl, fr, (cal_vals[0], cal_vals[1]), (cal_vals[2], cal_vals[3]))
    out[0] = float_to_us(out_1, default_us=NEUTRAL_US)
    out[1] = float_to_us(out_2, default_us=NEUTRAL_US)
    if weapon_enabled:
        out[2] = float_to_us(blade, default_us=BLADE_STOPPED_US)
        out[3] = float_to_us(arm, default_us=NEUTRAL_US)
    else:
        # Hard weapon-off interlock on every tick: human controls all weapon functions.
        out[2] = BLADE_STOPPED_US
        out[3] = NEUTRAL_US
    return out


def generate_ppm_frame(ch_us: list) -> np.ndarray:
    """Build one complete PPM frame as a 1D numpy float32 array of audio samples.
    Each sample is +1.0 (pulse) or -1.0 (gap). Non-finite/out-of-range channel
    values are sanitized so the PortAudio callback can never crash."""
    parts = []
    sanitized = []

    # Generate pulse-gap-pulse-gap wave based on channel lengths
    for idx, raw_us in enumerate(ch_us):
        default_us = BLADE_STOPPED_US if idx == 2 else NEUTRAL_US
        try:
            channel_us = float(raw_us)
        except (TypeError, ValueError):
            channel_us = float(default_us)
        if not math.isfinite(channel_us):
            channel_us = float(default_us)
        channel_us = min(max(1000.0, channel_us), 2000.0)
        sanitized.append(channel_us)

        parts.append(HIGH_PULSE_SAMPLES)
        number_of_low_samples = max(1, round((channel_us - PULSE_US) * SAMPLES_PER_US))
        parts.append(np.full(number_of_low_samples, LOW_SAMPLE_VAL, dtype=np.float32))

    # Generate final pulse to mark end of last channel's gap
    parts.append(HIGH_PULSE_SAMPLES)

    # Generate sync gap to fill remaining frame time (FRAME_US)
    used_us = sum(sanitized)
    number_of_low_samples = max(1, round((FRAME_US - used_us - PULSE_US) * SAMPLES_PER_US))
    parts.append(np.full(number_of_low_samples, LOW_SAMPLE_VAL, dtype=np.float32))

    return np.concatenate(parts)


# ── Low-latency PPM sample buffer ───────────────────────────────────────────
# Keeps at most ~1-2 PPM frames (~25-45 ms) queued ahead of PortAudio.
# If the producer is ever delayed, audio_callback generates a fresh frame on
# demand rather than padding with silence/low samples (preventing PPM glitches).

sample_buffer = np.empty(0, dtype=np.float32)
queue_cond = threading.Condition()
stop_event = threading.Event()


def extend_sample_queue():
    """Producer thread: keeps 1..FULL_QUEUE_SAMPLES_COUNT PPM frames ready."""
    global sample_buffer
    while not stop_event.is_set():
        with queue_cond:
            while len(sample_buffer) >= LOW_WATER_SAMPLES and not stop_event.is_set():
                queue_cond.wait(timeout=FULL_QUEUE_SLEEP_TIME)
        if stop_event.is_set():
            break

        with channels_lock:
            channels_snapshot = channels_us[:]
        frame = generate_ppm_frame(channels_snapshot)

        with queue_cond:
            if len(sample_buffer) < MAX_QUEUED_SAMPLES:
                sample_buffer = np.concatenate((sample_buffer, frame))


def audio_callback(outdata: np.ndarray, number_of_requested_samples: int, time_info, status):
    """Called by sounddevice whenever the output buffer needs refilling."""
    global sample_buffer
    with queue_cond:
        while len(sample_buffer) < number_of_requested_samples:
            with channels_lock:
                channels_snapshot = channels_us[:]
            frame = generate_ppm_frame(channels_snapshot)
            sample_buffer = np.concatenate((sample_buffer, frame))

        outdata[:, 0] = sample_buffer[:number_of_requested_samples]
        sample_buffer = sample_buffer[number_of_requested_samples:]
        if len(sample_buffer) < LOW_WATER_SAMPLES:
            queue_cond.notify()


def run_ppm_output(argv=None):
    """Enforce -real safety gate and run PPM audio output + /control/channels failsafe loop."""
    args = sys.argv[1:] if argv is None else list(argv)
    if not any(arg in ("-real", "--real") for arg in args):
        print(
            "REFUSING to send PPM commands to the robot without -real.\n"
            "Pass -real (or --real) to arm live transmitter output.",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(2)

    import sounddevice as sd
    from control_listener import STALE_SEC, get_channels, main as control_listener_main

    # Guarantee blade channel starts strictly stopped before any audio frame is generated
    with channels_lock:
        channels_us[:] = safe_channels_us(None, None, None, None, weapon_enabled=False)

    stop_event.clear()
    extend_sample_queue_thread = threading.Thread(target=extend_sample_queue, daemon=True)
    extend_sample_queue_thread.start()

    stream = sd.OutputStream(
        samplerate=SAMPLE_HZ,
        channels=1,
        dtype="float32",
        blocksize=BLOCKSIZE,
        latency="low",
        callback=audio_callback,
    )
    stream.start()

    control_channels_subscriber_thread = threading.Thread(target=control_listener_main, daemon=True)
    control_channels_subscriber_thread.start()

    weapon = os.environ.get("NEMESIS_PPM_WEAPON", "").lower() in ("1", "true", "yes")
    print(
        "PPM out: treads on channels 1-2"
        + (", blade on 3, arm on 4" if weapon else "; weapon channels LOCKED OFF (CH3=1000us, CH4=1500us)")
        + (f" | cal: {_CAL_DESC}" if _CAL_DESC else ""),
        flush=True,
    )

    try:
        dt = 0.01
        last_print = 0.0
        was_live = False
        while True:
            wL, wR, blade, arm = get_channels()
            next_us = safe_channels_us(wL, wR, blade, arm, weapon_enabled=weapon)
            live = (
                (wL is not None)
                and (wR is not None)
                and math.isfinite(float(wL))
                and math.isfinite(float(wR))
            )
            with channels_lock:
                # Failsafe: with no fresh finite command on /control/channels
                # (policy stopped, vision lost, node crashed) send neutral sticks
                # and blade stopped instead of repeating the last command.
                channels_us[:] = next_us

            if was_live and not live:
                print(
                    f"[WARN] PPM FAILSAFE: /control/channels lost or invalid (>{STALE_SEC:.2f}s) "
                    "-> treads=1500 us, blade=1000 us, arm=1500 us",
                    flush=True,
                )
            elif not was_live and live:
                print("[INFO] PPM LIVE: fresh /control/channels stream active", flush=True)
            was_live = live

            if time.monotonic() - last_print >= 1.0:
                last_print = time.monotonic()
                if live:
                    extra = ""
                    if weapon:
                        blade_str = f"{float(blade):+.2f}" if (blade is not None and math.isfinite(float(blade))) else "STOP"
                        arm_str = f"{float(arm):+.2f}" if (arm is not None and math.isfinite(float(arm))) else "0.00"
                        extra = f" blade={blade_str} arm={arm_str}"
                    text = f"PPM out: wL={float(wL):+.2f} wR={float(wR):+.2f}{extra}"
                else:
                    text = "PPM out: no command -> neutral (treads=1500, blade=1000, arm=1500)"
                print(text, flush=True)
            time.sleep(dt)
    except KeyboardInterrupt:
        print("Interrupted.")
    finally:
        with channels_lock:
            channels_us[:] = safe_channels_us(None, None, None, None, weapon_enabled=False)
        stop_event.set()
        with queue_cond:
            queue_cond.notify_all()
        stream.stop()
        stream.close()
        print("Stopped.")


if __name__ == "__main__":
    run_ppm_output()
