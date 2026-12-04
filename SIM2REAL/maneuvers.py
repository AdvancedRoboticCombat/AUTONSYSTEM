#!/usr/bin/env python3
"""
The test drives (README: "The test drives and what each one measures").

A maneuver is a plain dict:

    name       e.g. "step_fwd_0.6"
    kind       still, step, spin, arc, straight or doublet
    throttle   level while the command is on, -1..1 (+ = forward)
    turn       level while the command is on, -1..1 (+ = counter-clockwise)
    lead_s     zero command before it
    hold_s     how long the level is held (a doublet: each half, forward then back)
    tail_s     after it, while the robot comes to rest
    stop       how the level ends (default "zero"):
                 zero      the pilot sends zero through the tail
                 silence   the pilot sends nothing at all: the PPM output's failsafe has to stop the robot
                 override  the pilot presses OVERRIDE, as a person at the dashboard would, and sends
                           nothing more: channel_mux's sticks (centred) have to stop the robot
    and optionally, for fit():
    min_hold_s   the shortest hold worth playing (default MIN_HOLD_S)
    min_share    how far its level may be lowered, whatever the settings say

    command(m, t)    the (throttle, turn) to send t seconds after the start
    silent(m, t)     True when nothing at all is sent t seconds after the start
    duration(m)      its length, s
    mix(...)         the README's mixer: throttle and turn to left and right treads
    reach(m, k, lag) how far it can take the robot at the simulator's top speed and yaw rate
    fit(m, ...)      the maneuver shortened (and, if allowed, slowed) to the free floor
    session(spec)    "standard", "quick", "checks", "speed" or "name,name,..." as a list of maneuvers

    python SIM2REAL/maneuvers.py      prints the catalogue and the sessions

No ROS in here. test_pilot.py plays these.
"""
import math
import os
import sys
from pathlib import Path

# The simulator's numbers come from the simulator. It is a folder of scripts, and
# nothing here needs the GPU (a training job may own it).
os.environ.setdefault("DODGE_DEVICE", "cpu")
_SIM_DIR = str(Path(__file__).resolve().parent.parent / "auton_training")
if _SIM_DIR not in sys.path:
    sys.path.insert(0, _SIM_DIR)
from config import CTRL_DT, SAW_DR, V_MAX_FT, YAW_RATE_MAX        # noqa: E402

# The fastest the simulator lets our robot be: the top of its training ranges.
V_TOP = V_MAX_FT * SAW_DR["v_max"][1]                                         # 22.2 ft/s
YAW_TOP = YAW_RATE_MAX * max(SAW_DR["yaw"][1], SAW_DR["yaw_gain"][1])         # 8.6 rad/s

COAST_S = 0.5         # stopping allowance: the robot is taken to keep its speed this long after the command ends
SILENCE_S = 0.5       # the PPM output centres the sticks after this long without a command
# How much longer than a zero command each way of stopping keeps the robot going: a silence lasts
# SILENCE_S before the PPM output centres the sticks; an OVERRIDE press reaches channel_mux within
# 0.05 s (the dashboard publishes it at 20 Hz), and if no sticks come through the mux it is a silence too.
STOPS = {"zero": 0.0, "silence": SILENCE_S, "override": SILENCE_S + 0.1}
MIN_HOLD_S = 0.51     # a level held for less than this measures nothing: fit() does not go below it
SPIN_ROOM_FT = 1.0    # floor a turn on the spot is given all round


# ─── The mixer ────────────────────────────────────────────────────────────

def tread_k(half_track_ft):
    """The mixer's turn share (README "Commands"; deploy.SawPilot.tread_k)."""
    return half_track_ft * YAW_RATE_MAX / V_MAX_FT


def mix(throttle, turn, k):
    """Throttle and turn (-1..1) to (left, right) treads, exactly as the fight code does."""
    scale = max(1.0, abs(throttle) + k * abs(turn))
    return (throttle - k * turn) / scale, (throttle + k * turn) / scale


def unmix(left, right, k):
    """(left, right) treads back to (throttle, turn)."""
    return (left + right) / 2.0, (right - left) / (2.0 * k)


# ─── The catalogue ────────────────────────────────────────────────────────

def _m(name, kind, throttle=0.0, turn=0.0, hold_s=1.5, lead_s=0.51, tail_s=1.5, stop="zero", **more):
    """Times are whole control steps (0.03 s), so what is sent is exactly what is written here."""
    if stop not in STOPS:
        raise ValueError(f"{name}: stop must be one of {', '.join(STOPS)}, not {stop!r}")
    return dict(name=name, kind=kind, throttle=throttle, turn=turn, lead_s=lead_s, hold_s=hold_s, tail_s=tail_s,
                stop=stop, **more)


LEVELS = (0.3, 0.6, 1.0)
MANEUVERS = {m["name"]: m for m in [
    _m("still", "still", hold_s=2.01, lead_s=0.0, tail_s=0.0),
    *[_m(f"step_{way}_{level}", "step", throttle=sign * level)
      for level in LEVELS for way, sign in (("fwd", 1), ("rev", -1))],
    *[_m(f"spin_{way}_{level}", "spin", turn=sign * level)
      for level in LEVELS for way, sign in (("ccw", 1), ("cw", -1))],
    _m("arc_left", "arc", throttle=0.5, turn=0.3, hold_s=2.01),
    _m("arc_right", "arc", throttle=0.5, turn=-0.3, hold_s=2.01),
    _m("straight_fwd", "straight", throttle=0.4, hold_s=3.0, min_hold_s=1.5),     # drift only shows over a distance
    _m("straight_rev", "straight", throttle=-0.4, hold_s=3.0, min_hold_s=1.5),
    _m("doublet", "doublet", throttle=0.6, hold_s=0.42),
    # Not a measurement: a short hop the pilot adds by itself in --no-imu mode when it does not
    # know which way the robot faces. Always allowed to run slower than asked.
    _m("heading_probe", "step", throttle=0.3, hold_s=0.81, tail_s=1.02, min_share=0.5),
    # The robot checks (README "Robot checks", robot_report.py): slow on purpose, so they fit a
    # small floor and are safe to run before anyone knows how late the robot answers a command.
    # How late it starts and stops on a command (the long tail lets a late robot finish stopping):
    _m("latency_fwd", "step", throttle=0.3, hold_s=1.02, tail_s=2.01),
    _m("latency_rev", "step", throttle=-0.3, hold_s=1.02, tail_s=2.01),
    # How late it stops when the commands stop coming (PPM failsafe) and when OVERRIDE is pressed:
    _m("failsafe_stop", "step", throttle=0.3, hold_s=1.02, tail_s=2.52, stop="silence"),
    _m("override_stop", "step", throttle=-0.3, hold_s=1.02, tail_s=2.52, stop="override"),
    # Which way it turns, seen by the IMU and by the camera, against the command (+ = counter-clockwise):
    _m("turn_check_ccw", "arc", throttle=0.3, turn=0.3, hold_s=1.02),
    _m("turn_check_cw", "arc", throttle=0.3, turn=-0.3, hold_s=1.02),
]}

# Straight drives first, forward and back in turn so the robot stays near where it started;
# then the ones that leave it facing somewhere else.
SESSIONS = {
    "standard": ["still",
                 "step_fwd_0.3", "step_rev_0.3", "step_fwd_0.6", "step_rev_0.6", "step_fwd_1.0", "step_rev_1.0",
                 "straight_fwd", "straight_rev", "doublet",
                 "arc_left", "arc_right",
                 "spin_ccw_0.3", "spin_cw_0.3", "spin_ccw_0.6", "spin_cw_0.6", "spin_ccw_1.0", "spin_cw_1.0"],
    "quick": ["still", "step_fwd_0.6", "step_rev_0.6", "spin_ccw_0.6", "spin_cw_0.6"],
    # Run first, on a new floor or after anything in the radio chain changed (README "Robot checks")
    "checks": ["still", "latency_fwd", "latency_rev", "latency_fwd", "latency_rev", "failsafe_stop", "override_stop",
               "turn_check_ccw", "turn_check_cw", "still"],
    # Top speed and turn rate, once the checks have passed and cmd_lag_s is set from them
    "speed": ["step_fwd_0.3", "step_rev_0.3", "step_fwd_0.6", "step_rev_0.6", "step_fwd_1.0", "step_rev_1.0",
              "spin_ccw_0.6", "spin_cw_0.6", "spin_ccw_1.0", "spin_cw_1.0"],
}


def session(spec="standard"):
    """A session name, or maneuver names separated by commas, as a list of maneuvers (copies)."""
    names = SESSIONS.get(spec) or [n.strip() for n in spec.split(",") if n.strip()]
    unknown = [n for n in names if n not in MANEUVERS]
    if unknown:
        raise ValueError(f"unknown maneuver {unknown}; known: {', '.join(MANEUVERS)}; sessions: {', '.join(SESSIONS)}")
    return [dict(MANEUVERS[n]) for n in names]


# ─── Playing one ──────────────────────────────────────────────────────────

def _on_s(m):
    """Seconds the command is not zero."""
    return m["hold_s"] * (2 if m["kind"] == "doublet" else 1)


def duration(m):
    """Length of the maneuver, lead and tail included, s."""
    return m["lead_s"] + _on_s(m) + m["tail_s"]


def silent(m, t):
    """True when the maneuver sends nothing at all t seconds after it started: the tail of one
    that stops by silence or by OVERRIDE."""
    return m.get("stop", "zero") != "zero" and t - m["lead_s"] >= _on_s(m) - 1e-9


def command(m, t):
    """(throttle, turn) to send t seconds after the maneuver started (zero where silent() says
    nothing is sent)."""
    t -= m["lead_s"]
    if t < -1e-9 or t >= _on_s(m) - 1e-9:
        return 0.0, 0.0
    sign = -1.0 if m["kind"] == "doublet" and t >= m["hold_s"] - 1e-9 else 1.0
    return sign * m["throttle"], sign * m["turn"]


# ─── How much floor one needs ─────────────────────────────────────────────

def _sent(m, k):
    """The maneuver's (throttle, turn) after the mixer's scale-back: what the treads really get."""
    over = max(1.0, abs(m["throttle"]) + k * abs(m["turn"]))
    return m["throttle"] / over, m["turn"] / over


def coast(m, lag=0.0):
    """How long the robot is taken to keep its speed after maneuver m's level ends, s: COAST_S,
    plus ``lag`` (cmd_lag_s: how late the robot answers a command, so also how late a stop the
    pilot sends after an abort arrives), plus what the way it stops adds (STOPS)."""
    return COAST_S + lag + STOPS[m.get("stop", "zero")]


def reach(m, k, lag=0.0):
    """The most maneuver m can move and turn the robot, were it as fast as the simulator allows
    (V_TOP, YAW_TOP) and at that speed from the first instant until coast(m, lag) after the
    command ends: (ahead_ft, behind_ft, turn_rad).

    A straight drive needs its distance ahead of the robot (behind, in reverse; both for a
    doublet). One that turns can end up anywhere within that distance, so it reports the same
    distance both ways and the pilot gives it that much room all round."""
    throttle, turn = _sent(m, k)
    far = abs(throttle) * V_TOP * (m["hold_s"] + coast(m, lag))
    turned = abs(turn) * YAW_TOP * (_on_s(m) + coast(m, lag))
    if turn:
        far = max(far, SPIN_ROOM_FT)
        return far, far, turned
    if m["kind"] == "doublet":
        return far, far, 0.0
    return (far, 0.0, 0.0) if throttle > 0 else (0.0, far, 0.0)


def mildest(m, k, min_share=1.0):
    """m at the shortest hold and the lowest level fit() will go down to."""
    throttle, turn = _sent(m, k)
    share = min(1.0, m.get("min_share", min_share))
    return dict(m, hold_s=min(m["hold_s"], m.get("min_hold_s", MIN_HOLD_S)), throttle=throttle * share, turn=turn * share)


def fit(m, ahead_ft, behind_ft, k, min_share=1.0, lag=0.0):
    """Maneuver m as it can be played with this much free floor ahead of and behind the robot
    (``lag``: as in reach).

    First the hold is shortened, down to MIN_HOLD_S (or the maneuver's own "min_hold_s"). If
    that is not enough, throttle and turn are lowered together, down to ``min_share`` of what
    was asked (1.0: never lowered; a maneuver's own "min_share" wins). Returns the maneuver to
    play, or None when even its mildest form does not fit."""
    m = dict(m)
    ahead, behind, _ = reach(m, k, lag)
    if ahead <= ahead_ft and behind <= behind_ft:
        return m
    low = mildest(m, k, min_share)
    low_ahead, low_behind, _ = reach(low, k, lag)
    if low_ahead > ahead_ft or low_behind > behind_ft or not m["throttle"]:
        return None
    room = min(free for need, free in ((ahead, ahead_ft), (behind, behind_ft)) if need)
    throttle, turn = _sent(m, k)
    hold = room / (abs(throttle) * V_TOP) - coast(m, lag)
    if hold < low["hold_s"]:                    # too short to measure anything: slow it down instead
        share = room / (abs(throttle) * V_TOP * (low["hold_s"] + coast(m, lag)))
        hold = low["hold_s"]
        m["throttle"] = math.copysign(math.floor(abs(throttle) * share * 1000) / 1000, throttle)
        m["turn"] = turn * share
    m["hold_s"] = round(CTRL_DT * math.floor(hold / CTRL_DT + 1e-9), 4)
    return m


def describe(m):
    """One line: what the maneuver sends."""
    what = {"still": "nothing", "doublet": f"throttle {m['throttle']:+.2f} then {-m['throttle']:+.2f}"}.get(
        m["kind"], " ".join(f"{name} {m[name]:+.2f}" for name in ("throttle", "turn") if m[name]))
    then = {"silence": ", then silence", "override": ", then OVERRIDE"}.get(m.get("stop", "zero"), "")
    return f"{what} for {m['hold_s']:.2f} s" + (" each" if m["kind"] == "doublet" else "") + then


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="The test drives and the floor each one needs.")
    ap.add_argument("--cmd-lag", type=float, default=0.0, metavar="S",
                    help="cmd_lag_s: how late the robot answers a command (settings.yaml); adds to every reach")
    lag = ap.parse_args().cmd_lag
    k = tread_k(1.48)
    print(f"Simulator top speed {V_TOP:.1f} ft/s, top yaw rate {YAW_TOP:.1f} rad/s; mixer tread_k {k:.3f} (half track 1.48 ft); "
          f"cmd_lag_s {lag:g}\n")
    print(f"{'maneuver':15s} {'kind':9s} {'sends':52s} {'s':>5s}  needs at most (ft ahead, behind; rad)")
    for m in MANEUVERS.values():
        ahead, behind, turned = reach(m, k, lag)
        room = f"{ahead:5.1f} all round" if turned else f"{ahead:5.1f} {behind:5.1f}"
        print(f"{m['name']:15s} {m['kind']:9s} {describe(m):52s} {duration(m):5.2f}  {room}   {turned:5.1f}")
    for name, names in SESSIONS.items():
        print(f"\n{name} ({sum(duration(MANEUVERS[n]) for n in names):.0f} s of driving): {', '.join(names)}")
