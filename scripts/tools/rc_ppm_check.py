#!/usr/bin/env python3
"""Radiomaster Zorro RC joystick & PPM audio output calibration / verification tool.

Modes:
  --offline      No transmitter needed:
                   * Verifies pygame / SDL2 joystick subsystem & radiomaster_reader build.
                   * Verifies sounddevice / PortAudio and lists all audio output devices
                     with 44100 Hz compatibility for nemesis_control/src/sim2real.py.
                   * Safely extracts float_to_us() & generate_ppm_frame() from sim2real.py
                     (via AST, without starting its live audio threads) and verifies neutral
                     failsafe encoding (CH3 blade = 1000 us stopped!) and pulse/sync timings.
  --live         Default when --offline is omitted. Adds live Radiomaster Zorro checks:
                   * Detects SDL joysticks & /dev/input/js* conflicts (e.g. non-RC index 0).
                   * Measures neutral center offset & jitter on CH1-CH4 (treads, blade, arm).
                   * Optional interactive min/max full-travel verification (--travel).
  --audio-test   Streams safe neutral PPM ([1500, 1500, 1000, 1500, ...]) to the audio
                 output for a few seconds to verify real-time PortAudio callback health
                 and let you confirm neutral bars on the Zorro trainer monitor.

Usage:
    .venv/bin/python scripts/tools/rc_ppm_check.py --offline
    .venv/bin/python scripts/tools/rc_ppm_check.py --offline --audio-test
    .venv/bin/python scripts/tools/rc_ppm_check.py --live --travel
    .venv/bin/python scripts/tools/rc_ppm_check.py --live --quick --audio-test
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import math
import os
import select
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

# Hide pygame banner and allow headless SDL joystick initialization
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
if not os.environ.get("DISPLAY"):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from test_exports import queue_files
SIM2REAL_PATH = REPO_ROOT / "nemesis_control" / "src" / "sim2real.py"
TREAD_CAL_PATH = REPO_ROOT / "nemesis_control" / "tread_calibration.json"
POLICY_YAML_PATH = REPO_ROOT / "nemesis_policy_engine" / "config" / "saw_policy.yaml"
READ_TX_BIN = REPO_ROOT / "install" / "radiomaster_reader" / "lib" / "radiomaster_reader" / "read_tx"

CHANNEL_LABELS = [
    ("CH1", "Left tread"),
    ("CH2", "Right tread"),
    ("CH3", "Blade (-1=stop)"),
    ("CH4", "Arm torque"),
]

_PURE_SIM2REAL_CONSTS = {
    "SAMPLE_HZ",
    "NUM_CHANNELS",
    "FRAME_US",
    "PULSE_US",
    "BLOCKSIZE",
    "HIGH_SAMPLE_VAL",
    "LOW_SAMPLE_VAL",
    "SAMPLES_PER_US",
    "NUM_HIGH_SAMPLES_PER_PULSE",
    "HIGH_PULSE_SAMPLES",
    "NEUTRAL_US",
    "BLADE_STOPPED_US",
}
_PURE_SIM2REAL_FUNCS = {"float_to_us", "generate_ppm_frame"}


def load_sim2real_ppm_module(path: Path = SIM2REAL_PATH) -> dict[str, Any]:
    """Safely extract pure PPM constants and functions from sim2real.py via AST.

    sim2real.py executes live threads and sd.OutputStream at module top level, so
    we NEVER import it directly; instead we compile only its constant definitions
    and pure waveform helper functions into an isolated namespace.
    """
    src = path.read_text()
    tree = ast.parse(src, filename=str(path))
    safe_body: list[ast.stmt] = []
    has_blade_init_stop = False

    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if targets and all(name in _PURE_SIM2REAL_CONSTS for name in targets):
                safe_body.append(node)
            # Verify safety initialization: channels_us[2] = BLADE_STOPPED_US
            for t in node.targets:
                if (
                    isinstance(t, ast.Subscript)
                    and isinstance(t.value, ast.Name)
                    and t.value.id == "channels_us"
                    and isinstance(t.slice, ast.Constant)
                    and t.slice.value == 2
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "BLADE_STOPPED_US"
                ):
                    has_blade_init_stop = True
        elif isinstance(node, ast.FunctionDef) and node.name in _PURE_SIM2REAL_FUNCS:
            safe_body.append(node)

    mod = ast.Module(body=safe_body, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict[str, Any] = {"math": math, "np": np}
    exec(compile(mod, str(path), "exec"), ns)
    ns["_has_blade_init_stop"] = has_blade_init_stop
    ns["_has_real_gate"] = ("-real" in src and "--real" in src)
    return ns


def check_tread_calibration(path: Path = TREAD_CAL_PATH) -> dict[str, Any]:
    """Validate nemesis_control/tread_calibration.json (2x2 Tank/Arcade mixer & optional IMU dynamics)."""
    checks: list[dict[str, str]] = []
    info: dict[str, Any] = {"path": str(path), "exists": path.is_file(), "checks": checks}

    if not path.is_file():
        checks.append({
            "name": "tread_calibration_json",
            "status": "WARN",
            "detail": f"Missing {path.relative_to(REPO_ROOT)} (sim2real.py uses default identity tank mixer; run scripts/self_calibrate.sh)",
        })
        return info

    try:
        cal = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(cal, dict):
            raise ValueError("JSON root must be an object")
    except Exception as exc:
        checks.append({"name": "tread_calibration_json", "status": "FAIL", "detail": f"Invalid JSON: {exc}"})
        return info

    info["calibration"] = cal
    mode = str(cal.get("mode", "custom"))
    fwd = cal.get("fwd_vec")
    turn = cal.get("turn_vec")
    turn_rate = cal.get("turn_rate_rps")

    issues: list[str] = []
    if not (isinstance(fwd, list) and len(fwd) == 2 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in fwd)):
        issues.append(f"invalid fwd_vec={fwd!r}")
    if not (isinstance(turn, list) and len(turn) == 2 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in turn)):
        issues.append(f"invalid turn_vec={turn!r}")

    if not issues:
        fx, fy = float(fwd[0]), float(fwd[1])
        tx, ty = float(turn[0]), float(turn[1])
        fnorm = math.hypot(fx, fy)
        tnorm = math.hypot(tx, ty)
        det = abs(fx * ty - fy * tx)
        if fnorm < 0.25 or tnorm < 0.25:
            issues.append(f"degenerate zero vector (|fwd|={fnorm:.2f}, |turn|={tnorm:.2f})")
        elif det < 0.25 * fnorm * tnorm:
            issues.append(f"fwd_vec={fwd} and turn_vec={turn} are nearly collinear (det={det:.2f})")
    if turn_rate is not None:
        try:
            tr = float(turn_rate)
            if not (math.isfinite(tr) and 0.3 <= tr <= 20.0):
                issues.append(f"unusual turn_rate_rps={tr}")
        except (TypeError, ValueError):
            issues.append(f"non-numeric turn_rate_rps={turn_rate!r}")

    if issues:
        checks.append({"name": "tread_calibration_json", "status": "FAIL", "detail": "; ".join(issues)})
        return info

    extras = []
    if cal.get("max_speed_ft_s") is not None:
        extras.append(f"v_max={cal['max_speed_ft_s']} ft/s")
    if cal.get("peak_accel_ft_s2") is not None:
        extras.append(f"a_peak={cal['peak_accel_ft_s2']} ft/s^2")
    if cal.get("gyro_sign") is not None:
        extras.append(f"gyro_sign={float(cal['gyro_sign']):+.1f}")
    extra_s = f" | {', '.join(extras)}" if extras else ""
    checks.append({
        "name": "tread_calibration_json",
        "status": "PASS",
        "detail": f"mode={mode}, fwd_vec={fwd}, turn_vec={turn}, turn_rate_rps={turn_rate}{extra_s}",
    })

    # Optional cross-check of gyro_sign against saw_policy.yaml when present
    if cal.get("gyro_sign") is not None and POLICY_YAML_PATH.is_file():
        try:
            import yaml
            raw = yaml.safe_load(POLICY_YAML_PATH.read_text(encoding="utf-8")) or {}
            pol_gs = raw.get("/**", {}).get("ros__parameters", {}).get("gyro_sign")
            if pol_gs is not None and float(pol_gs) != float(cal["gyro_sign"]):
                checks.append({
                    "name": "tread_cal_gyro_sign",
                    "status": "WARN",
                    "detail": f"tread_calibration.json gyro_sign={cal['gyro_sign']} != saw_policy.yaml gyro_sign={pol_gs}",
                })
        except Exception:
            pass

    return info


def decode_ppm_frame(samples: np.ndarray, sample_hz: float, high_thresh: float = 0.0) -> dict[str, Any]:
    """Decode pulse widths, channel periods, and sync gap from a 1-frame PPM audio array."""
    is_high = samples > high_thresh
    padded = np.concatenate([[False], is_high, [False]])
    diff = np.diff(padded.astype(np.int8))
    rising = np.where(diff == 1)[0]
    falling = np.where(diff == -1)[0]

    us_per_sample = 1_000_000.0 / float(sample_hz)
    pulse_widths_us = [(int(f - r)) * us_per_sample for r, f in zip(rising, falling)]
    channel_periods_us = [
        (int(rising[i + 1] - rising[i])) * us_per_sample for i in range(len(rising) - 1)
    ]
    sync_gap_us = (len(samples) - int(falling[-1])) * us_per_sample if len(falling) > 0 else 0.0
    frame_total_us = len(samples) * us_per_sample
    return {
        "num_pulses": len(rising),
        "pulse_widths_us": [round(x, 1) for x in pulse_widths_us],
        "channel_periods_us": [round(x, 1) for x in channel_periods_us],
        "sync_gap_us": round(sync_gap_us, 1),
        "frame_total_us": round(frame_total_us, 1),
        "num_samples": int(len(samples)),
    }


def list_linux_js_devices() -> list[dict[str, str]]:
    """Inspect /proc/bus/input/devices to map /dev/input/js* to hardware names."""
    js_nodes = sorted(glob.glob("/dev/input/js*"))
    if not js_nodes:
        return []
    devices: list[dict[str, str]] = []
    proc_path = Path("/proc/bus/input/devices")
    if not proc_path.is_file():
        return [{"device": p, "name": "unknown"} for p in js_nodes]
    text = proc_path.read_text(errors="ignore")
    for block in text.split("\n\n"):
        name = ""
        handlers = ""
        for line in block.splitlines():
            if line.startswith("N: Name="):
                name = line.split("=", 1)[1].strip().strip('"')
            elif line.startswith("H: Handlers="):
                handlers = line.split("=", 1)[1].strip()
        for tok in handlers.split():
            if tok.startswith("js"):
                devices.append({"device": f"/dev/input/{tok}", "name": name or "unknown"})
    return devices


def check_sdl_and_radiomaster_offline() -> dict[str, Any]:
    """Verify pygame / SDL2 joystick subsystem and radiomaster_reader build."""
    checks: list[dict[str, str]] = []
    info: dict[str, Any] = {"checks": checks}

    try:
        import pygame

        pygame.init()
        pygame.joystick.init()
        sdl_ver = ".".join(str(x) for x in pygame.get_sdl_version())
        js_count = pygame.joystick.get_count()
        sdl_joysticks = []
        for idx in range(js_count):
            js = pygame.joystick.Joystick(idx)
            js.init()
            sdl_joysticks.append({
                "index": idx,
                "name": js.get_name(),
                "axes": js.get_numaxes(),
                "buttons": js.get_numbuttons(),
                "hats": js.get_numhats(),
            })
            js.quit()
        pygame.joystick.quit()
        pygame.quit()

        info.update({
            "pygame_version": pygame.version.ver,
            "sdl_version": sdl_ver,
            "sdl_joysticks": sdl_joysticks,
        })
        checks.append({
            "name": "pygame_sdl2",
            "status": "PASS",
            "detail": f"pygame {pygame.version.ver} / SDL {sdl_ver} OK ({js_count} SDL joystick(s) connected)",
        })
    except Exception as exc:
        checks.append({"name": "pygame_sdl2", "status": "FAIL", "detail": f"pygame/SDL init failed: {exc}"})

    linux_js = list_linux_js_devices()
    info["linux_js_devices"] = linux_js
    if linux_js:
        desc = ", ".join(f"{d['device']}={d['name']}" for d in linux_js)
        checks.append({"name": "linux_js_devices", "status": "PASS", "detail": desc})

    if READ_TX_BIN.is_file():
        checks.append({"name": "radiomaster_ros_bin", "status": "PASS", "detail": f"Built: {READ_TX_BIN.relative_to(REPO_ROOT)}"})
    else:
        checks.append({
            "name": "radiomaster_ros_bin",
            "status": "WARN",
            "detail": "radiomaster_reader/read_tx not built yet (run scripts/build.sh)",
        })

    return info


def check_audio_and_ppm_offline() -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
    """Verify PortAudio/sounddevice devices and sim2real.py PPM waveform encoding."""
    checks: list[dict[str, str]] = []
    info: dict[str, Any] = {"checks": checks}

    # 1. Validate sim2real.py PPM functions and waveform
    ppm_ns = None
    if not SIM2REAL_PATH.is_file():
        checks.append({"name": "sim2real_file", "status": "FAIL", "detail": f"Missing {SIM2REAL_PATH}"})
        return info, None

    try:
        ppm_ns = load_sim2real_ppm_module(SIM2REAL_PATH)
        sample_hz = int(ppm_ns["SAMPLE_HZ"])
        num_ch = int(ppm_ns["NUM_CHANNELS"])
        frame_us = int(ppm_ns["FRAME_US"])
        pulse_us = int(ppm_ns["PULSE_US"])
        neutral_us = int(ppm_ns["NEUTRAL_US"])
        blade_stop_us = int(ppm_ns["BLADE_STOPPED_US"])
        float_to_us = ppm_ns["float_to_us"]
        generate_ppm_frame = ppm_ns["generate_ppm_frame"]

        info["ppm_config"] = {
            "sample_hz": sample_hz,
            "num_channels": num_ch,
            "frame_us": frame_us,
            "pulse_us": pulse_us,
            "blocksize": int(ppm_ns["BLOCKSIZE"]),
            "neutral_us": neutral_us,
            "blade_stopped_us": blade_stop_us,
            "blade_starts_stopped": bool(ppm_ns["_has_blade_init_stop"]),
        }

        # Check float_to_us edge cases & NaN/inf failsafe
        f2u_errors = []
        expected_cases = [
            (-1.0, 1000, neutral_us),
            (0.0, 1500, neutral_us),
            (1.0, 2000, neutral_us),
            (-2.0, 1000, neutral_us),
            (2.0, 2000, neutral_us),
            (float("nan"), neutral_us, neutral_us),
            (float("inf"), blade_stop_us, blade_stop_us),
            (float("-inf"), blade_stop_us, blade_stop_us),
        ]
        for val, want, default_arg in expected_cases:
            got = float_to_us(val, default_arg)
            if got != want:
                f2u_errors.append(f"float_to_us({val}, {default_arg})={got} != {want}")
        if f2u_errors:
            checks.append({"name": "ppm_float_to_us", "status": "FAIL", "detail": "; ".join(f2u_errors)})
        else:
            checks.append({
                "name": "ppm_float_to_us",
                "status": "PASS",
                "detail": "[-1..+1] -> [1000..2000] us, clamping & NaN/Inf failsafe verified",
            })

        # Verify neutral failsafe frame + extremes
        neutral_channels = [neutral_us] * num_ch
        neutral_channels[2] = blade_stop_us
        test_vectors = [
            ("neutral_failsafe", neutral_channels),
            ("all_min_1000us", [1000] * num_ch),
            ("all_max_2000us", [2000] * num_ch),
        ]
        ppm_issues = []
        decoded_neutral = None
        us_per_sample = 1_000_000.0 / sample_hz
        tol_us = max(35.0, 1.5 * us_per_sample)

        for vec_name, ch_list in test_vectors:
            wave = generate_ppm_frame(ch_list)
            dec = decode_ppm_frame(wave, sample_hz)
            if vec_name == "neutral_failsafe":
                decoded_neutral = dec
            if dec["num_pulses"] != num_ch + 1:
                ppm_issues.append(f"{vec_name}: expected {num_ch + 1} pulses, got {dec['num_pulses']}")
                continue
            for idx, pw in enumerate(dec["pulse_widths_us"]):
                if abs(pw - pulse_us) > tol_us:
                    ppm_issues.append(f"{vec_name} pulse[{idx}]={pw:.1f}us (expected {pulse_us}us)")
            for idx, (got_us, want_us) in enumerate(zip(dec["channel_periods_us"], ch_list)):
                if abs(got_us - want_us) > tol_us:
                    ppm_issues.append(f"{vec_name} CH{idx+1}={got_us:.1f}us (expected {want_us}us)")
            if abs(dec["frame_total_us"] - frame_us) > 120.0:
                ppm_issues.append(f"{vec_name} frame={dec['frame_total_us']:.1f}us (expected {frame_us}us)")
            if dec["sync_gap_us"] < 3500.0:
                ppm_issues.append(f"{vec_name} sync_gap={dec['sync_gap_us']:.1f}us (< 3500us!)")

        info["neutral_ppm_decoded"] = decoded_neutral
        if not ppm_ns["_has_blade_init_stop"]:
            ppm_issues.append("sim2real.py does not initialize channels_us[2] = BLADE_STOPPED_US")

        if ppm_issues:
            checks.append({"name": "ppm_waveform", "status": "FAIL", "detail": "; ".join(ppm_issues)})
        else:
            assert decoded_neutral is not None
            gate_note = ", -real gate OK" if ppm_ns.get("_has_real_gate") else ""
            checks.append({
                "name": "ppm_waveform",
                "status": "PASS",
                "detail": f"Neutral PPM decoded OK: {decoded_neutral['num_pulses']} pulses, "
                f"CH1-4={decoded_neutral['channel_periods_us'][:4]} us (blade=1000us stop{gate_note}), "
                f"sync={decoded_neutral['sync_gap_us']:.0f}us, frame={decoded_neutral['frame_total_us']:.0f}us "
                f"({1e6 / decoded_neutral['frame_total_us']:.1f} Hz)",
            })
    except Exception as exc:
        checks.append({"name": "ppm_waveform", "status": "FAIL", "detail": f"Failed testing sim2real.py PPM: {exc}"})
        return info, None

    # 2. PortAudio / sounddevice check
    try:
        import sounddevice as sd

        default_in, default_out = sd.default.device
        all_devs = sd.query_devices()
        out_devices = []
        analog_candidates = []
        default_ok = False
        default_name = None

        for idx, dev in enumerate(all_devs):
            if dev["max_output_channels"] <= 0:
                continue
            try:
                sd.check_output_settings(
                    device=idx, channels=1, dtype="float32", samplerate=sample_hz
                )
                supports_ppm = True
            except Exception:
                supports_ppm = False
            is_default = (idx == default_out)
            if is_default:
                default_ok = supports_ppm
                default_name = dev["name"]
            lower_name = dev["name"].lower()
            if any(tok in lower_name for tok in ("analog", "headphone", "line", "usb", "speaker", "alc")):
                analog_candidates.append(f"[{idx}] {dev['name']}")
            out_devices.append({
                "index": idx,
                "name": dev["name"],
                "max_output_channels": int(dev["max_output_channels"]),
                "default_samplerate": float(dev["default_samplerate"]),
                "supports_sim2real_ppm": supports_ppm,
                "is_default": is_default,
            })

        info["audio_default_output"] = {"index": default_out, "name": default_name, "supports_ppm": default_ok}
        info["audio_output_devices"] = out_devices

        if not out_devices:
            checks.append({"name": "audio_devices", "status": "FAIL", "detail": "No PortAudio output devices found!"})
        elif not default_ok:
            checks.append({
                "name": "audio_devices",
                "status": "FAIL",
                "detail": f"Default output [{default_out}] {default_name!r} does not support {sample_hz}Hz 1ch float32!",
            })
        else:
            analog_hint = (
                f" | analog/3.5mm candidates: {', '.join(analog_candidates)}"
                if analog_candidates
                else " | verify OS default sink routes to 3.5mm/trainer jack (not HDMI)"
            )
            checks.append({
                "name": "audio_devices",
                "status": "PASS",
                "detail": f"{len(out_devices)} output device(s); default=[{default_out}] '{default_name}' supports {sample_hz}Hz PPM{analog_hint}",
            })
    except Exception as exc:
        checks.append({"name": "audio_devices", "status": "FAIL", "detail": f"sounddevice/PortAudio error: {exc}"})

    return info, ppm_ns


def run_neutral_audio_test(
    ppm_ns: dict[str, Any],
    seconds: float = 2.5,
    device: Optional[int] = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """Stream safe neutral PPM to PortAudio and check for real-time callback errors."""
    import sounddevice as sd

    sample_hz = int(ppm_ns["SAMPLE_HZ"])
    blocksize = int(ppm_ns["BLOCKSIZE"])
    num_ch = int(ppm_ns["NUM_CHANNELS"])
    neutral_ch = [int(ppm_ns["NEUTRAL_US"])] * num_ch
    neutral_ch[2] = int(ppm_ns["BLADE_STOPPED_US"])

    frame = ppm_ns["generate_ppm_frame"](neutral_ch)
    frame_len = len(frame)
    cursor = [0]
    callbacks = [0]
    underflows = [0]
    status_flags: list[str] = []

    def _callback(outdata: np.ndarray, frames: int, _time_info: Any, status: Any) -> None:
        callbacks[0] += 1
        if status:
            status_flags.append(str(status))
            if getattr(status, "output_underflow", False):
                underflows[0] += 1
        idx = cursor[0]
        # Tile neutral frame continuously with zero heap jitter
        end = idx + frames
        if end <= frame_len:
            outdata[:, 0] = frame[idx:end]
            cursor[0] = 0 if end == frame_len else end
        else:
            written = 0
            while written < frames:
                take = min(frames - written, frame_len - idx)
                outdata[written : written + take, 0] = frame[idx : idx + take]
                written += take
                idx = (idx + take) % frame_len
            cursor[0] = idx

    if not quiet:
        print(
            f"\n[PPM AUDIO TEST] Streaming SAFE NEUTRAL PPM ({seconds:.1f}s @ {sample_hz} Hz)..."
        )
        print("  CH1=1500us (0%)  CH2=1500us (0%)  CH3=1000us (BLADE OFF)  CH4=1500us (0%)")
        print("  Check Zorro trainer monitor: all drive/arm centered, blade at -100%.")

    t0 = time.perf_counter()
    stream = None
    try:
        stream = sd.OutputStream(
            samplerate=sample_hz,
            channels=1,
            dtype="float32",
            blocksize=blocksize,
            device=device,
            callback=_callback,
        )
        stream.start()
        time.sleep(seconds)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        return {
            "status": "FAIL",
            "detail": f"Audio stream failed: {exc}",
            "callbacks": callbacks[0],
            "underflows": underflows[0],
        }
    finally:
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    elapsed = max(time.perf_counter() - t0, 1e-6)
    expected_cb = int(elapsed * sample_hz / blocksize)
    if callbacks[0] == 0:
        status = "FAIL"
        detail = "Audio stream opened but 0 callbacks fired"
    elif underflows[0] > 0:
        status = "WARN"
        detail = f"{callbacks[0]} callbacks in {elapsed:.2f}s (~{expected_cb} expected), {underflows[0]} underflow(s)"
    else:
        status = "PASS"
        detail = f"{callbacks[0]} callbacks in {elapsed:.2f}s, 0 underflows, clean stream stop/close"

    return {
        "status": status,
        "detail": detail,
        "elapsed_s": round(elapsed, 2),
        "callbacks": callbacks[0],
        "expected_callbacks": expected_cb,
        "underflows": underflows[0],
        "status_flags": status_flags[:10],
    }


def _bar(val: float, width: int = 21) -> str:
    clamped = max(-1.0, min(1.0, val))
    pos = int(round((clamped + 1.0) * 0.5 * (width - 1)))
    mid = width // 2
    chars = ["-" for _ in range(width)]
    chars[mid] = "|"
    chars[pos] = "#"
    return "[" + "".join(chars) + "]"


def run_live_joystick_check(
    ppm_ns: Optional[dict[str, Any]],
    joystick_index: Optional[int],
    center_seconds: float,
    do_travel: bool,
    travel_seconds: float,
    quiet: bool = False,
) -> dict[str, Any]:
    """Read Radiomaster Zorro axes live: center drift, noise, optional full-travel sweep."""
    import pygame

    checks: list[dict[str, str]] = []
    info: dict[str, Any] = {"checks": checks}
    float_to_us = (
        ppm_ns["float_to_us"]
        if ppm_ns and "float_to_us" in ppm_ns
        else (lambda v, d=1500: round(500 * max(-1.0, min(1.0, float(v))) + 1500))
    )

    pygame.init()
    pygame.joystick.init()
    js = None
    try:
        count = pygame.joystick.get_count()
        joys = []
        for idx in range(count):
            j = pygame.joystick.Joystick(idx)
            j.init()
            joys.append({"index": idx, "name": j.get_name(), "axes": j.get_numaxes(), "buttons": j.get_numbuttons()})
            j.quit()
        info["detected_joysticks"] = joys

        if count == 0:
            linux_js = list_linux_js_devices()
            extra = (
                f" (Linux sees {linux_js}, which SDL ignores as non-joysticks.)"
                if linux_js
                else ""
            )
            checks.append({
                "name": "rc_connection",
                "status": "FAIL",
                "detail": f"No SDL joystick detected{extra}. Connect Radiomaster Zorro via USB and select 'USB Joystick (HID)'.",
            })
            return info

        # Select joystick
        chosen_idx: Optional[int] = None
        if joystick_index is not None:
            if 0 <= joystick_index < count:
                chosen_idx = joystick_index
            else:
                checks.append({
                    "name": "rc_connection",
                    "status": "FAIL",
                    "detail": f"Requested --joystick {joystick_index} out of range (0..{count - 1})",
                })
                return info
        else:
            # Prefer a joystick with >= 4 axes (ideally containing radiomaster/edgetx/zorro/opentx)
            for j in joys:
                if j["axes"] >= 4 and any(k in j["name"].lower() for k in ("radiomaster", "zorro", "edgetx", "opentx", "tx")):
                    chosen_idx = j["index"]
                    break
            if chosen_idx is None:
                for j in joys:
                    if j["axes"] >= 4:
                        chosen_idx = j["index"]
                        break

        if chosen_idx is None:
            checks.append({
                "name": "rc_connection",
                "status": "FAIL",
                "detail": f"No joystick with >= 4 axes found (saw: {joys})",
            })
            return info

        js = pygame.joystick.Joystick(chosen_idx)
        js.init()
        n_axes = js.get_numaxes()
        js_name = js.get_name()
        info["selected_joystick"] = {
            "index": chosen_idx,
            "name": js_name,
            "axes": n_axes,
            "buttons": js.get_numbuttons(),
        }

        if chosen_idx != 0:
            checks.append({
                "name": "rc_sdl_index",
                "status": "WARN",
                "detail": f"Selected index {chosen_idx} ('{js_name}'), but radiomaster_reader/read_tx.cpp opens SDL index 0 "
                f"(currently '{joys[0]['name']}'). Unplug other HID controllers!",
            })
        else:
            checks.append({
                "name": "rc_connection",
                "status": "PASS",
                "detail": f"SDL[0] '{js_name}' ({n_axes} axes, {js.get_numbuttons()} buttons)",
            })

        # Phase 1: Neutral / center drift check
        if not quiet:
            print(f"\n[RC NEUTRAL] Keep sticks HANDS-OFF / centered ({center_seconds:.1f}s) on '{js_name}'...")
        samples: list[list[float]] = []
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < center_seconds:
            pygame.event.pump()
            samples.append([float(js.get_axis(a)) for a in range(min(n_axes, 8))])
            time.sleep(0.01)

        arr = np.asarray(samples, dtype=np.float64)
        neutral_stats = []
        center_issues = []
        for ch_idx in range(min(4, arr.shape[1])):
            col = arr[:, ch_idx]
            mean_v = float(np.mean(col))
            std_v = float(np.std(col))
            min_v = float(np.min(col))
            max_v = float(np.max(col))
            us_v = float_to_us(mean_v)
            ch_code, ch_desc = CHANNEL_LABELS[ch_idx]
            neutral_stats.append({
                "channel": ch_code,
                "label": ch_desc,
                "mean": round(mean_v, 4),
                "std": round(std_v, 5),
                "min": round(min_v, 4),
                "max": round(max_v, 4),
                "ppm_us": us_v,
            })
            if std_v > 0.015:
                center_issues.append(f"{ch_code} noisy (std={std_v:.4f})")
            if ch_idx == 2:
                # Blade / throttle: either parked safely low (<= -0.9) or centered (~0)
                if mean_v > -0.85 and abs(mean_v) > 0.08:
                    center_issues.append(f"CH3 blade neither stopped (-1.0) nor centered (mean={mean_v:+.3f}, {us_v}us)")
            else:
                if abs(mean_v) > 0.08:
                    center_issues.append(f"{ch_code} off-center (mean={mean_v:+.3f}, {us_v}us — check trim/subtrim!)")

        info["neutral_check"] = neutral_stats
        if center_issues:
            checks.append({"name": "rc_neutral_drift", "status": "WARN", "detail": "; ".join(center_issues)})
        else:
            summary_str = "  ".join(f"{s['channel']}={s['mean']:+.3f}({s['ppm_us']}us)" for s in neutral_stats)
            checks.append({"name": "rc_neutral_drift", "status": "PASS", "detail": summary_str})

        # Phase 2: Interactive min/max travel check
        if do_travel:
            is_tty = sys.stdin.isatty()
            if not quiet:
                print()
                print("=" * 72)
                print(f"RC STICK TRAVEL CHECK ({travel_seconds:.0f}s — press ENTER when done)")
                print("Move BOTH gimbals through FULL min/max on CH1-CH4 (drive, blade, arm).")
                print("=" * 72)
            mins = [1e9] * min(4, n_axes)
            maxs = [-1e9] * min(4, n_axes)
            t1 = time.perf_counter()
            last_draw = 0.0
            try:
                while time.perf_counter() - t1 < travel_seconds:
                    if is_tty:
                        ready, _, _ = select.select([sys.stdin], [], [], 0.0)
                        if ready:
                            sys.stdin.readline()
                            break
                    pygame.event.pump()
                    vals = [float(js.get_axis(a)) for a in range(min(4, n_axes))]
                    for i, v in enumerate(vals):
                        mins[i] = min(mins[i], v)
                        maxs[i] = max(maxs[i], v)
                    now = time.perf_counter()
                    if not quiet and (now - last_draw) >= 0.08:
                        last_draw = now
                        rem = max(0.0, travel_seconds - (now - t1))
                        line = "  ".join(
                            f"CH{i+1}:{vals[i]:+.2f}[{mins[i]:+.2f},{maxs[i]:+.2f}]"
                            for i in range(len(vals))
                        )
                        print(f"\r{rem:4.1f}s | {line}   ", end="", flush=True)
                    time.sleep(0.01)
            except KeyboardInterrupt:
                pass
            if not quiet:
                print()

            travel_stats = []
            travel_issues = []
            for i in range(len(mins)):
                ch_code, ch_desc = CHANNEL_LABELS[i]
                lo, hi = mins[i], maxs[i]
                span = hi - lo
                full_range = (lo <= -0.90) and (hi >= 0.90)
                travel_stats.append({
                    "channel": ch_code,
                    "label": ch_desc,
                    "min": round(lo, 4),
                    "max": round(hi, 4),
                    "span": round(span, 4),
                    "ppm_min_us": float_to_us(lo),
                    "ppm_max_us": float_to_us(hi),
                    "full_range_ok": full_range,
                })
                if not full_range:
                    travel_issues.append(f"{ch_code} range [{lo:+.2f}..{hi:+.2f}] (expected <=-0.90 to >=+0.90)")
            info["travel_check"] = travel_stats
            if travel_issues:
                checks.append({"name": "rc_stick_travel", "status": "WARN", "detail": "; ".join(travel_issues)})
            else:
                checks.append({
                    "name": "rc_stick_travel",
                    "status": "PASS",
                    "detail": "All 4 channels reached full [-1..+1] travel ([1000..2000] us)",
                })

        checks.append({"name": "rc_clean_shutdown", "status": "PASS", "detail": "SDL joystick closed cleanly"})
    finally:
        if js is not None:
            try:
                js.quit()
            except Exception:
                pass
        try:
            pygame.joystick.quit()
            pygame.quit()
        except Exception:
            pass

    return info


def print_report(report: dict[str, Any]) -> None:
    print("=" * 72)
    print(f"RADIOMASTER RC & PPM AUDIO CHECK  (mode={report['mode']})")
    print("=" * 72)

    sdl = report.get("sdl_offline") or {}
    if sdl.get("checks"):
        print("\n[SDL2 / Radiomaster Environment]")
        for c in sdl["checks"]:
            print(f"  [{c['status']:4s}] {c['name']:24s} {c['detail']}")

    ppm = report.get("ppm_offline") or {}
    if ppm.get("checks"):
        print("\n[PPM Waveform & Audio Output Devices]")
        for c in ppm["checks"]:
            print(f"  [{c['status']:4s}] {c['name']:24s} {c['detail']}")
        devs = ppm.get("audio_output_devices") or []
        if devs:
            print("\n  Available Audio Output Devices:")
            for d in devs:
                mark = "*" if d["is_default"] else " "
                ok = "44.1kHz OK" if d["supports_sim2real_ppm"] else "NO 44.1kHz"
                print(
                    f"   {mark}[{d['index']:2d}] {d['name']:<40s} "
                    f"out={d['max_output_channels']:2d}ch  sr={int(d['default_samplerate'])}Hz  ({ok})"
                )

    tcal = report.get("tread_calibration") or {}
    if tcal.get("checks"):
        print("\n[Tread Mixer Calibration (tread_calibration.json)]")
        for c in tcal["checks"]:
            print(f"  [{c['status']:4s}] {c['name']:24s} {c['detail']}")

    aud = report.get("audio_test")
    if aud:
        print("\n[Live Neutral PPM Audio Stream Test]")
        print(f"  [{aud['status']:4s}] {'neutral_ppm_stream':24s} {aud['detail']}")

    live = report.get("live_rc")
    if live:
        print("\n[Live Radiomaster Joystick]")
        for c in live.get("checks", []):
            print(f"  [{c['status']:4s}] {c['name']:24s} {c['detail']}")
        if live.get("neutral_check"):
            print("\n  Neutral Readings (CH1-CH4):")
            for s in live["neutral_check"]:
                print(
                    f"    {s['channel']} ({s['label']:<15s})  mean={s['mean']:+.4f}  "
                    f"std={s['std']:.5f}  {_bar(s['mean'])}  {s['ppm_us']} us"
                )
        if live.get("travel_check"):
            print("\n  Min/Max Travel Readings (CH1-CH4):")
            for s in live["travel_check"]:
                tag = "OK" if s["full_range_ok"] else "SHORT"
                print(
                    f"    {s['channel']} ({s['label']:<15s})  [{s['min']:+.3f} .. {s['max']:+.3f}]  "
                    f"[{s['ppm_min_us']}..{s['ppm_max_us']} us]  ({tag})"
                )

    print("\n" + "-" * 72)
    print(f"OVERALL: {report['overall_status']}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Verify Radiomaster Zorro RC joystick inputs and sim2real PPM audio output.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Offline check only (no TX required)")
    mode.add_argument("--live", action="store_true", help="Check live Radiomaster joystick (default)")
    ap.add_argument("--live-only", action="store_true", help="With --live, skip offline device listing checks")
    ap.add_argument("--joystick", type=int, default=None, help="Explicit SDL joystick index")
    ap.add_argument("--center-seconds", type=float, default=2.5, help="Hands-off center drift window (default: 2.5s)")
    ap.add_argument("--travel", action="store_true", help="Run interactive min/max full-travel stick sweep")
    ap.add_argument("--travel-seconds", type=float, default=12.0, help="Duration of --travel sweep (default: 12s)")
    ap.add_argument("--quick", action="store_true", help="Skip interactive travel sweep in live mode")
    ap.add_argument(
        "--audio-test",
        action="store_true",
        help="Open PortAudio stream and send safe neutral PPM (CH3 blade=1000us) briefly",
    )
    ap.add_argument("--audio-seconds", type=float, default=2.5, help="Duration of --audio-test (default: 2.5s)")
    ap.add_argument("--audio-device", type=int, default=None, help="Explicit PortAudio output device index")
    ap.add_argument("--json", action="store_true", help="Print JSON report to stdout")
    ap.add_argument("--output", default=None, help="Write JSON report to path")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero on WARN as well as FAIL")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    is_offline = args.offline
    mode_name = "offline" if is_offline else ("live-only" if args.live_only else "live+offline")
    if args.audio_test:
        mode_name += "+audio"

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode_name,
        "sdl_offline": None,
        "ppm_offline": None,
        "tread_calibration": None,
        "audio_test": None,
        "live_rc": None,
    }

    ppm_ns = None
    if is_offline or not args.live_only:
        report["sdl_offline"] = check_sdl_and_radiomaster_offline()
        ppm_info, ppm_ns = check_audio_and_ppm_offline()
        report["ppm_offline"] = ppm_info
        report["tread_calibration"] = check_tread_calibration(TREAD_CAL_PATH)
    elif SIM2REAL_PATH.is_file():
        ppm_ns = load_sim2real_ppm_module(SIM2REAL_PATH)

    if args.audio_test and ppm_ns is not None:
        report["audio_test"] = run_neutral_audio_test(
            ppm_ns, seconds=args.audio_seconds, device=args.audio_device, quiet=args.json
        )

    if not is_offline:
        do_travel = args.travel or (not args.quick and sys.stdin.isatty() and not args.json)
        report["live_rc"] = run_live_joystick_check(
            ppm_ns=ppm_ns,
            joystick_index=args.joystick,
            center_seconds=args.center_seconds,
            do_travel=do_travel,
            travel_seconds=args.travel_seconds,
            quiet=args.json,
        )

    statuses: list[str] = []
    for key in ("sdl_offline", "ppm_offline", "tread_calibration", "live_rc"):
        sec = report.get(key)
        if sec and "checks" in sec:
            statuses.extend(c["status"] for c in sec["checks"])
    if report["audio_test"]:
        statuses.append(report["audio_test"]["status"])

    if "FAIL" in statuses:
        overall = "FAIL"
    elif "WARN" in statuses:
        overall = "WARN"
    else:
        overall = "PASS"
    report["overall_status"] = overall

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
        if not is_offline or args.audio_test:
            queue_files("diagnostics", out_path, [out_path])

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_report(report)

    if overall == "FAIL":
        return 1
    if args.strict and overall == "WARN":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
