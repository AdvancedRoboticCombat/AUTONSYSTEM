#!/usr/bin/env python3
"""
Robot checks: what the robot, the radio link and the camera really do, read from one
recorded run folder (README, "Robot checks"). The numbers to know before the robot is
handed to the test pilot at speed, or to the policy:

    command -> moving   how late the robot starts and stops on a command (PPM output, radio, ESCs),
                        seen by the camera and by the IMU
    failsafe            how long it keeps going when the commands stop coming
    OVERRIDE            how long it keeps going after OVERRIDE is pressed
    turning             which way it turns on a + (counter-clockwise) turn command, by the IMU and the camera
    speed               steady speed per throttle level, time to get there, time and distance to stop
    camera              frame rate, gaps, noise at rest, detection rate, phantom opponents, and how late a
                        position is: grabbed -> published (dashboard's vision.csv) -> received (position.csv)

    python SIM2REAL/robot_report.py SIM2REAL/runs/<run>           # robot_report.md and .json in the run folder
    python SIM2REAL/robot_report.py RUN_A RUN_B --compare OUT.md   # the runs side by side (camera settings,
                                                                   # before and after a fix)
    python SIM2REAL/robot_report.py --selftest                     # made-up runs with known numbers

Any run folder works; the "checks" session (test_pilot.py --maneuvers checks) has every check
in it, other sessions have what their maneuvers show. Numpy only: no ROS, torch or simulator.

How a start or a stop is timed. The distance the camera saw the robot cover along its line
(or the speed the IMU's acceleration adds up to, or the gyro's yaw rate) is fitted with a
"knee": flat, then rising like a first-order lag or like a constant acceleration, whichever
fits better (a stop: steady, then flattening). The knee is when the robot began to move (to
slow down). That is earlier than any "it has moved 0.3 ft" threshold, and does not depend on
how hard the robot accelerates. Two clocks are used for the camera: when the frame was
grabbed (vision.csv, the robot's own timing plus about a frame of exposure and transfer) and
when the position reached the recorder (position.csv: what the pilot and the policy live by).
"""
import argparse
import csv
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

CTRL_DT = 0.03                       # the pilot's and the policy's control step, s
SILENCE_S = 0.5                      # the PPM output centres the sticks after this long without a command
ZERO = 0.02                          # a command smaller than this is no command
MPH = 3600.0 / 5280.0                # ft/s to mph
HALF_TRACK_FT, V_MAX_FT, YAW_RATE_MAX = 1.48, 22.64, 7.5    # the mixer's defaults (auton_training/config.py)
# The policy is trained for a command delay (act_lag) and an observation delay (obs_lag) of at
# most these (auton_training/config.py SAW_DR): it has never seen a robot slower to answer.
SIM_ACT_LAG_MAX, SIM_OBS_LAG_MAX = 0.12, 0.14

# Limits of the checks: (PASS up to, WARN up to; FAIL beyond), or for the "_min" ones (PASS from,
# WARN from; FAIL below). Starting points, set from the simulator's ranges and the pilot's settings;
# change them here when the robot says otherwise.
LIMITS = dict(
    loop_s=(SIM_ACT_LAG_MAX + SIM_OBS_LAG_MAX, 0.5),   # command -> the camera's position shows it moving
    act_s=(SIM_ACT_LAG_MAX, 0.3),                       # command -> treads (camera grab clock)
    failsafe_s=(SILENCE_S + 0.15, SILENCE_S + 0.4),     # last command -> slowing, PPM failsafe
    override_s=(0.35, SILENCE_S + 0.35),                # OVERRIDE pressed -> slowing (warn: through the failsafe)
    rate_min=(30.0, 20.0),                              # positions per second
    gap_s=(0.15, 0.5),                                  # longest stretch without a fix while driving
    vision_p95_s=(0.06, 0.10),                          # frame grabbed -> positions published
    noise_ft=(0.15, 0.30),                              # scatter of the position at rest
    detect_min=(0.98, 0.90),                            # share of processed frames with Nemesis detected
    phantom=(0.01, 0.05),                               # share of frames with an "opponent" when alone
)

wrap = lambda a: (np.asarray(a) + math.pi) % (2 * math.pi) - math.pi
mad = lambda r: 1.4826 * float(np.median(np.abs(r - np.median(r)))) if len(r) else float("nan")


# ─── Reading a run folder ─────────────────────────────────────────────────

def read_csv(path):
    """A CSV as {column: array}: float where every value is a number (empty = nan),
    str otherwise. A missing file gives {}."""
    path = Path(path)
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return {}
    out = {}
    for i, key in enumerate(rows[0]):
        col = [(r[i] if i < len(r) else "").strip() for r in rows[1:]]
        try:
            out[key.strip()] = np.array([float(v) if v else math.nan for v in col], dtype=float)
        except ValueError:
            out[key.strip()] = np.array(col, dtype=object)
    return out


def _sorted(table, key="t"):
    if not table or key not in table or not len(table[key]):
        return {}
    order = np.argsort(table[key], kind="stable")
    return {k: v[order] for k, v in table.items()}


def load(run_dir):
    """Everything robot_report needs from a run folder (README, "A run folder")."""
    d = Path(run_dir)
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    run = SimpleNamespace(dir=d, name=d.name, meta=meta)
    mixer = meta.get("mixer") or {}
    run.k = float(mixer.get("tread_k") or (mixer.get("half_track_ft") or HALF_TRACK_FT) * YAW_RATE_MAX / V_MAX_FT)
    run.limits = meta.get("limits") or {}

    cmd = _sorted(read_csv(d / "commands.csv"))
    run.ct = cmd.get("t", np.zeros(0))
    left, right = cmd.get("left", np.zeros(0)), cmd.get("right", np.zeros(0))
    run.thr, run.trn = (left + right) / 2.0, (right - left) / (2.0 * run.k)

    pos = _sorted(read_csv(d / "position.csv"))
    ok = np.isfinite(pos["t"] + pos["x_ft"] + pos["y_ft"]) if pos else np.zeros(0, bool)
    run.pos_all_t = pos["t"][ok] if pos else np.zeros(0)
    fix = ok & (pos.get("coasting", np.zeros(len(ok))) < 0.5) if pos else ok
    run.pos = (pos["t"][fix], np.array([pos["x_ft"][fix], pos["y_ft"][fix]])) if pos else (np.zeros(0), np.zeros((2, 0)))
    run.pos_coasting = float(1.0 - fix.sum() / max(ok.sum(), 1)) if pos else math.nan
    run.pos_transport = (pos["t"] - pos.get("t_stamp", pos["t"]))[ok] if pos else np.zeros(0)

    imu = _sorted(read_csv(d / "imu.csv"))
    run.has_imu = bool(imu) and len(imu["t"]) > 20
    if run.has_imu:
        run.it = imu["t"]
        run.gyro = imu.get("gyro_z", np.full(len(run.it), np.nan))
        run.acc = np.array([imu.get("accel_x", np.full(len(run.it), np.nan)), imu.get("accel_y", np.full(len(run.it), np.nan))])

    ev = read_csv(d / "events.csv")
    run.events = sorted((float(t), str(e), str(m), str(x)) for t, e, m, x in
                        zip(ev.get("t", []), ev.get("event", []), ev.get("maneuver", []), ev.get("detail", [])))

    run.frames = np.sort(read_csv(d / "frames.csv").get("t", np.zeros(0)))
    run.vision = _sorted(read_csv(d / "vision.csv"), "t_grab")
    run.camera = json.loads((d / "camera.json").read_text()) if (d / "camera.json").exists() else {}
    run.grab = None                       # Nemesis fixes on the camera's grab clock, if the dashboard wrote them
    v = run.vision
    if v and "nem_x" in v:
        seen = np.isfinite(v["nem_x"] + v["nem_y"]) & (v.get("nem_seen", np.ones(len(v["t_grab"]))) > 0.5)
        if seen.sum() > 20:
            run.grab = (v["t_grab"][seen], np.array([v["nem_x"][seen], v["nem_y"][seen]]))
    return run


# ─── The maneuvers in a run ───────────────────────────────────────────────

def _guess_stop(name):
    return "silence" if "failsafe" in name else "override" if name.startswith("override") else "zero"


def maneuvers(run):
    """One entry per maneuver_start in events.csv: name, settings (meta.json, as played), times of
    its start, end and, for override_stop, the press and when /nemesis/override was heard on; the
    window of data that belongs to it; and whether it was aborted."""
    ev = run.events
    played = list(run.meta.get("maneuvers") or [])
    starts = [(t, m) for t, e, m, _ in ev if e == "maneuver_start"]
    out = []
    for i, (t, name) in enumerate(starts):
        nxt = starts[i + 1][0] if i + 1 < len(starts) else math.inf
        ends = [(te, e) for te, e, m, _ in ev if e in ("maneuver_end", "abort") and m == name and t < te <= nxt]
        t_end, how = ends[0] if ends else (min(nxt, t + 10.0), "maneuver_end")
        settings = next((s for s in played if s.get("name") == name and abs(float(s.get("t_start", -1e9)) - t) < 1.0), {})
        m = SimpleNamespace(name=name, t=t, t_end=t_end, aborted=how == "abort", settings=settings,
                            stop=settings.get("stop") or _guess_stop(name), press=None, heard=None)
        if m.stop == "override":
            m.press = next((te for te, e, _, _ in ev if e == "override_press" and t <= te <= t_end + 0.1), None)
            if m.press is not None:
                m.heard = next((te for te, e, _, _ in ev if e == "override_on" and te >= m.press - 0.01), None)
        # Its data: from the standing start to when the robot should be at rest, cut where somebody
        # else starts driving (a command after the maneuver that is not zero) or the next one starts
        after = m.press if m.press is not None else t_end
        hi = min(nxt - 0.05, after + (4.0 if m.stop == "override" else 1.0))
        later = (run.ct > after + 0.05) & (run.ct < hi) & ((np.abs(run.thr) > ZERO) | (np.abs(run.trn) > ZERO))
        if later.any():
            hi = float(run.ct[later][0])
        if m.stop != "override":              # the driver took the robot: what follows is the driver's
            taken = [te for te, e, _, _ in ev if e == "override_on" and t < te < hi]
            hi = min([hi] + taken)
        prev_end = out[-1].hi if out else -math.inf
        m.lo, m.hi = max(t - 1.0, prev_end), hi
        out.append(m)
    return out


def commands_of(run, m):
    """The maneuver's commands: (times, throttle, turn) inside its window."""
    w = (run.ct >= m.lo) & (run.ct <= m.hi)
    return run.ct[w], run.thr[w], run.trn[w]


def describe_drive(run, m):
    """What the maneuver commanded: kind (still, throttle, spin, arc, doublet), levels, when the
    level came on, when it ended (t_last: last command with it) and the time of the stop command
    (zero: the first zero sent; silence: the last command; override: the press)."""
    t, thr, trn = commands_of(run, m)
    on = (np.abs(thr) > ZERO) | (np.abs(trn) > ZERO)
    d = SimpleNamespace(kind="still", throttle=0.0, turn=0.0, t_on=None, t_last=None, t_stop=None)
    if not on.any():
        return d
    i, j = np.nonzero(on)[0][[0, -1]]
    d.t_on, d.t_last = float(t[i]), float(t[j])
    d.throttle, d.turn = float(np.median(thr[on])), float(np.median(trn[on]))
    signs = np.sign(thr[on][np.abs(thr[on]) > ZERO])
    flips = np.count_nonzero(np.diff(signs)) if len(signs) else 0
    has_thr, has_trn = np.abs(d.throttle) > ZERO, np.abs(d.turn) > ZERO
    d.kind = "doublet" if flips else "arc" if has_thr and has_trn else "throttle" if has_thr else "spin"
    if m.stop == "override" and m.press is not None:
        d.t_stop = m.press
    elif m.stop == "silence":
        d.t_stop = d.t_last
    else:
        zero = np.nonzero((t > d.t_last) & ~on)[0]
        d.t_stop = float(t[zero[0]]) if len(zero) else d.t_last + CTRL_DT
    return d


# ─── Timing a start or a stop: the knee fit ───────────────────────────────

def _shape(u, T, edge, form, rate):
    """Distance (rate=False) or speed (rate=True), per unit of speed, u s after the knee, for a
    start or a stop that is a first-order lag ("lag", time constant T) or a constant
    acceleration lasting T ("ramp")."""
    a = np.maximum(u, 0.0)
    if edge == "start":
        if form == "lag":
            return 1.0 - np.exp(-a / T) if rate else a - T * (1.0 - np.exp(-a / T))
        return np.minimum(a / T, 1.0) if rate else np.where(a < T, a * a / (2 * T), a - T / 2)
    # stop: steady before the knee
    if form == "lag":
        return np.where(u < 0, 1.0, np.exp(-a / T)) if rate else np.where(u < 0, u, T * (1.0 - np.exp(-a / T)))
    return np.where(u < 0, 1.0, np.maximum(1.0 - a / T, 0.0)) if rate else \
        np.where(u < 0, u, np.where(a < T, a - a * a / (2 * T), T / 2))


def knee(t, y, edge, lo, hi, rate=False, step=0.005):
    """Fit y = a + b * shape(t - knee) for the knee in [lo, hi], over both shapes and a range of
    T. Returns SimpleNamespace(t, err, T, form, b (speed), r2), or None when the data cannot say.

    ``err`` is how well the data pin the knee: half the spread of the knees whose best fit is
    within one noise variance of the best one (a profile likelihood). With a noisy camera a later
    knee and a quicker rise fit about as well as an earlier knee and a slower one; err says so.
    The profile runs on below ``lo`` (a knee there is impossible, but the data may favour it): a fit
    pressed against the bound gets the wide err it deserves, not one cut off by the bound."""
    if len(t) < 8 or hi <= lo:
        return None
    yc = y - y.mean()

    def fit(tks, Ts, form):
        F = _shape(t[None, None, :] - tks[:, None, None], Ts[None, :, None], edge, form, rate)
        Fc = F - F.mean(-1, keepdims=True)
        ss = (Fc * Fc).sum(-1)
        b = (Fc * yc).sum(-1) / np.maximum(ss, 1e-12)
        sse = ((yc - b[..., None] * Fc) ** 2).sum(-1)
        return np.where((b > 0) & (ss > 1e-9), sse, np.inf), b

    below = min(0.3, max(lo - float(t[0]) - 0.05, 0.0))
    tks, Ts = np.arange(lo - below, hi + 1e-9, step), np.geomspace(0.02, 1.5, 28)
    ok = tks >= lo - 1e-9
    profile, best = np.full(len(tks), np.inf), None
    for form in ("lag", "ramp"):
        sse, b = fit(tks, Ts, form)
        profile = np.minimum(profile, sse.min(axis=1))
        sse = np.where(ok[:, None], sse, np.inf)
        i, j = np.unravel_index(np.argmin(sse), sse.shape)
        if np.isfinite(sse[i, j]) and (best is None or sse[i, j] < best.sse):
            best = SimpleNamespace(t=float(tks[i]), T=float(Ts[j]), form=form, sse=float(sse[i, j]), b=float(b[i, j]))
    if best is None:
        return None
    fine_t = np.arange(max(lo, best.t - 0.012), min(hi, best.t + 0.012) + 1e-9, 0.0005)
    fine_T = np.geomspace(best.T / 1.15, best.T * 1.15, 7)
    sse, b = fit(fine_t, fine_T, best.form)
    i, j = np.unravel_index(np.argmin(sse), sse.shape)
    if sse[i, j] < best.sse:
        best.t, best.T, best.sse, best.b = float(fine_t[i]), float(fine_T[j]), float(sse[i, j]), float(b[i, j])
    noise_var = best.sse / max(len(t) - 4, 1)
    inside = tks[profile <= best.sse + noise_var]
    best.err = max(float(inside.max() - inside.min()) / 2, step) if len(inside) else step
    best.r2 = 1.0 - best.sse / max(float((yc ** 2).sum()), 1e-12)
    return best


def settle(k, share=0.95):
    """Seconds after the knee until the move is ``share`` done (90 %: up to speed; 95 %: stopped)."""
    return -k.T * math.log(1.0 - share) if k.form == "lag" else k.T * (share if share < 1 else 1.0)


def _first_run(mask, n=3):
    """Index of the first sample that starts n samples in a row of mask, or None."""
    run = np.convolve(mask.astype(int), np.ones(n, int), "valid") == n
    i = np.nonzero(run)[0]
    return int(i[0]) if len(i) else None


def _slope(t, y):
    """Straight-line slope of y against t and its standard error, from the scatter about the line.
    Times are centred first: run clocks are seconds since 1970, which leaves a plain fit ill-conditioned."""
    tc = t - t.mean()
    sxx = float(np.dot(tc, tc))
    b = float(np.dot(tc, y - y.mean()) / sxx)
    res = y - y.mean() - b * tc
    return b, math.sqrt(float(np.dot(res, res)) / max(len(t) - 2, 1) / sxx)


def up_to_speed(start, t_end):
    """When to start measuring the steady speed of a drive that started at the knee ``start`` and
    ended at ``t_end``: once it is 90 % up to speed, but no sooner than halfway and no later than
    three quarters of the way. On a noisy camera the start knee cannot tell a slow start from a
    late one, so its 90 % time alone can be far too early (speed reads low) or too late (none)."""
    span = t_end - start.t
    return start.t + min(max(settle(start, 0.9), 0.5 * span), 0.75 * span)


def _speeding_up(t, y, v):
    """True if a curve fits the stretch clearly better than a line, bending upward: still
    speeding up when it was told to stop. Its speed then is a lower bound."""
    if len(t) < 10 or not v:
        return False
    tc = t - t.mean()
    (c, b, a), cov = np.polyfit(tc, y, 2, cov=True)
    dv = 2 * c * (tc[-1] - tc[0]) * math.copysign(1.0, v)
    return bool(dv > 2 * 2 * (tc[-1] - tc[0]) * math.sqrt(max(cov[0, 0], 0.0)) and dv > 0.05 * abs(v))


def track_motion(t_all, xy_all, d, m):
    """A throttle-only drive on one camera track: when it started and stopped moving, its steady
    speed, and how long it took to get up to speed and to stop. None when the track cannot say."""
    w = (t_all >= m.lo) & (t_all <= m.hi)
    t, xy = t_all[w], xy_all[:, w]
    rest = (t >= d.t_on - 0.7) & (t <= d.t_on + 0.02)
    if len(t) < 20 or rest.sum() < 5:
        return None
    p0 = np.median(xy[:, rest], axis=1)
    noise = max(float(np.median([mad(c) for c in xy[:, rest]])), 0.02)
    rel = xy - p0[:, None]
    dist = np.hypot(*rel)
    thr = max(0.25, 5 * noise)
    i = _first_run((dist > thr) & (t >= d.t_on))
    if i is None:
        return None
    far = rel[:, dist > max(thr, 0.5 * dist.max())]
    axis = np.linalg.svd(far @ far.T)[0][:, 0]
    s = axis @ rel
    if np.median(s[dist > thr]) < 0:
        s, axis = -s, -axis
    out = SimpleNamespace(noise=noise, travel=float(dist.max()))
    # Start: from the standing start to shortly after it was first clearly moving
    t_cross = float(t[i])
    pick = (t >= d.t_on - 0.4) & (t <= t_cross + 0.45)
    out.start = knee(t[pick], s[pick], "start", d.t_on - 0.05, t_cross)
    if out.start is None:
        return None
    # Stop: its knee lies after the stop was sent (nothing can answer it sooner) and before the
    # end of the window, by which the robot is at rest (no threshold: a slow robot stops in less
    # distance than the camera's noise). The fit runs from when it was up to speed to the end.
    out.stop = None
    lo_k = max(d.t_stop - 0.05, out.start.t + 0.05)
    hi_k = min(float(t[-1]) - 0.3, lo_k + 3.0)
    if hi_k > lo_k:
        # A delay moves the stop as much as the start, so the drive lasts about as long as it was told to
        pick = t >= up_to_speed(out.start, out.start.t + max(d.t_stop - d.t_on, lo_k - out.start.t))
        out.stop = knee(t[pick], s[pick], "stop", lo_k, hi_k)
    # Steady speed: the slope from when it was up to speed to the stop knee (all of it: a noisy
    # camera needs the length)
    out.steady = out.steady_err = None
    out.speeding_up = False
    if out.stop is not None:
        span = out.stop.t - out.start.t
        # if the camera lost it for most of that stretch, from sooner (the speeding-up flag then
        # says whether it was still getting faster)
        a1 = up_to_speed(out.start, out.stop.t)
        for a, need in ((a1, 10), (out.start.t + 0.25 * span, 10), (a1, 6)):
            pick = (t >= a) & (t <= out.stop.t - 0.02)
            if np.count_nonzero(pick) >= need and out.stop.t - a >= 0.15:
                out.steady, out.steady_err = _slope(t[pick], s[pick])
                out.speeding_up = _speeding_up(t[pick], s[pick], out.steady)
                break
    out.stop_ft = out.stop.b * (out.stop.T if out.stop.form == "lag" else out.stop.T / 2) if out.stop else None
    return out


def imu_motion(run, d, m, near=None):
    """A throttle-only drive on the IMU: its acceleration (along whichever axis the robot drove,
    whatever way the IMU is mounted) added up to a speed, and the knees of that speed."""
    if not run.has_imu:
        return None
    w = (run.it >= m.lo) & (run.it <= m.hi)
    t, acc = run.it[w], run.acc[:, w]
    ok = np.isfinite(acc).all(axis=0)
    t, acc = t[ok], acc[:, ok]
    rest = (t >= d.t_on - 0.7) & (t <= d.t_on)
    if len(t) < 20 or rest.sum() < 5:
        return None
    da = acc - np.median(acc[:, rest], axis=1, keepdims=True)
    lo_t = near - 0.3 if near is not None else d.t_on
    pick = (t >= lo_t) & (t <= lo_t + 0.8)
    if pick.sum() < 5:
        return None
    axis = np.linalg.svd(da[:, pick] @ da[:, pick].T)[0][:, 0]
    a = axis @ da
    v = np.concatenate([[0.0], np.cumsum(0.5 * (a[1:] + a[:-1]) * np.diff(t))])
    v -= np.median(v[rest])
    if np.max(v[pick]) < -np.min(v[pick]):
        v = -v
    top = float(np.max(v[t >= d.t_on])) if np.any(t >= d.t_on) else 0.0
    i = _first_run((v > 0.3 * top) & (t >= d.t_on))
    if i is None or top <= 0:
        return None
    t_cross = float(t[i])
    pick = (t >= d.t_on - 0.4) & (t <= t_cross + 0.3)
    k = knee(t[pick], v[pick], "start", d.t_on - 0.05, t_cross, rate=True)
    return k if k is not None and k.r2 > 0.8 else None


def gyro_motion(run, d, m):
    """A turn on the gyro: the knees of the yaw rate, and the steady yaw rate (rad/s, + = ccw as
    the IMU reports it)."""
    if not run.has_imu:
        return None
    w = (run.it >= m.lo) & (run.it <= m.hi) & np.isfinite(run.gyro)
    t, g = run.it[w], run.gyro[w]
    rest = (t >= d.t_on - 0.7) & (t <= d.t_on)
    if len(t) < 20 or rest.sum() < 5:
        return None
    g = g - np.median(g[rest])
    moving = (t >= d.t_on) & (t <= d.t_stop + 2.0)
    if not moving.any():
        return None
    sign = 1.0 if np.max(g[moving]) >= -np.min(g[moving]) else -1.0
    u = sign * g
    top = float(np.max(u[moving]))
    i = _first_run((u > 0.3 * top) & (t >= d.t_on))
    if i is None:
        return None
    out = SimpleNamespace(rate=None)
    t_cross = float(t[i])
    pick = (t >= d.t_on - 0.4) & (t <= t_cross + 0.3)
    out.start = knee(t[pick], u[pick], "start", d.t_on - 0.05, t_cross, rate=True)
    j = _first_run((t > t_cross + 0.1) & (u < 0.5 * top))
    out.stop = None
    if j is not None and out.start is not None:
        t_half = float(t[j])
        pick = (t >= max(out.start.t + 0.1, t_half - 0.6)) & (t <= t_half + 0.8)
        out.stop = knee(t[pick], u[pick], "stop", max(out.start.t + 0.05, t_half - 0.6), t_half, rate=True)
    if out.start is not None and out.stop is not None:
        a = max(out.start.t + settle(out.start, 0.9), out.stop.t - 0.5)
        steady = (t >= a) & (t <= out.stop.t)
        if steady.sum() >= 3:
            out.rate = sign * float(np.median(u[steady]))
    return out


def camera_turn(run, d, m):
    """Turn rate of the camera track through an arc, rad/s (+ = counter-clockwise in the arena
    frame), and its uncertainty; None when the track cannot say. The moving part of the track is
    cut into three stretches of equal time; the turn is the angle between the chords joining their
    centroids. A slow arc is only a few feet long, and averaging whole stretches beats the camera's
    scatter where headings from short windows do not."""
    t_all, xy_all = run.grab if run.grab is not None else run.pos
    w = (t_all >= d.t_on - 0.7) & (t_all <= m.hi)
    t, xy = t_all[w], xy_all[:, w]
    rest = t <= d.t_on + 0.02
    if len(t) < 20 or rest.sum() < 5:
        return None
    p0 = np.median(xy[:, rest], axis=1)
    noise = max(float(np.median([mad(c) for c in xy[:, rest]])), 0.02)
    dist = np.hypot(*(xy - p0[:, None]))
    i = _first_run((dist > max(0.25, 3 * noise)) & (t >= d.t_on))
    if i is None:
        return None
    # From when it started to move (the knee of its distance from where it stood: an arc of less
    # than half a circle only gets farther away) for as long as it was told to drive (a delay
    # moves the stop as much as the start)
    pick = (t >= d.t_on - 0.4) & (t <= float(t[i]) + 0.45)
    k = knee(t[pick], dist[pick], "start", d.t_on - 0.05, float(t[i]))
    t0 = k.t if k is not None else float(t[i])
    t1 = min(t0 + max(d.t_stop - d.t_on, 0.2), float(t[-1]))
    edges = np.linspace(t0, t1, 4)
    parts = [(t >= edges[k]) & (t < edges[k + 1] + (1e-9 if k == 2 else 0.0)) for k in range(3)]
    if min(p.sum() for p in parts) < 4:
        return None
    c = [xy[:, p].mean(axis=1) for p in parts]
    var = [noise ** 2 / p.sum() for p in parts]
    tau = [float(t[p].mean()) for p in parts]
    a_, b_ = c[1] - c[0], c[2] - c[1]
    la, lb = float(np.hypot(*a_)), float(np.hypot(*b_))
    if min(la, lb) < 3 * noise / 2:
        return None
    angle = math.atan2(a_[0] * b_[1] - a_[1] * b_[0], float(a_ @ b_))
    err = math.sqrt((var[0] + var[1]) / la ** 2 + (var[1] + var[2]) / lb ** 2)
    dt = (tau[2] - tau[0]) / 2                 # the chords' directions are the headings at their middles
    return SimpleNamespace(rate=angle / dt, err=err / dt)


# ─── The camera on its own ────────────────────────────────────────────────

def _stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    return dict(p50=float(np.median(x)), p95=float(np.percentile(x, 95)), max=float(np.max(x)), n=int(len(x)))


def camera_stats(run, ms):
    """Frame rate, gaps, latency, noise and detection, from position.csv, frames.csv and vision.csv."""
    out = dict(config=run.camera)
    t = run.pos_all_t
    if len(t) > 2:
        dt = np.diff(t)
        out["position_rate_hz"] = float(1.0 / np.median(dt))
        out["position_interval_s"] = _stats(dt)
    out["coasting_share"] = run.pos_coasting
    out["ros_delivery_s"] = _stats(run.pos_transport)
    # Gaps in real fixes while a maneuver was running (the pilot stops when one passes stale_s)
    tf = run.pos[0]
    gaps = [np.diff(np.r_[m.t, tf[(tf > m.t) & (tf < m.t_end)], m.t_end]).max() for m in ms if m.t_end > m.t]
    out["longest_gap_s"] = float(max(gaps)) if gaps else None
    # Scatter at rest: still maneuvers, and the standing start of every other one
    dev = []
    for m in ms:
        d = describe_drive(run, m)
        a, b = (m.t, m.t_end) if d.kind == "still" else (m.lo, d.t_on - 0.05)
        tt, xy = run.pos
        sel = (tt >= a) & (tt <= b)
        if sel.sum() >= 8:
            dev.append(xy[:, sel] - np.median(xy[:, sel], axis=1, keepdims=True))
    if dev:
        dev = np.concatenate(dev, axis=1).ravel()
        out["noise_ft"] = 1.4826 * float(np.median(np.abs(dev)))
    if len(run.frames) > 2:
        dt = np.diff(run.frames)
        out["camera_fps"] = float(1.0 / np.median(dt))
        out["frame_interval_s"] = _stats(dt)
        out["frame_gaps"] = int(np.count_nonzero(dt > 2.5 * np.median(dt)))
    v = run.vision
    if v:
        n = len(v["t_grab"])
        out["vision_rows"] = n
        out["vision_latency_s"] = _stats(v["t_out"] - v["t_grab"])
        if n > 2:
            out["vision_fps"] = float((n - 1) / (v["t_grab"][-1] - v["t_grab"][0]))
        seq = v.get("seq")
        if seq is not None and n > 1:
            out["frames_skipped_share"] = float(1.0 - (n - 1) / max(seq[-1] - seq[0], 1))
        seen = v.get("nem_seen", np.zeros(n))
        out["nemesis_detected_share"] = float(np.mean(seen > 0.5)) if n else None
        conf = v.get("nem_conf", np.full(n, np.nan))
        out["nemesis_conf_p50"] = float(np.nanmedian(conf)) if np.isfinite(conf).any() else None
        opp = v.get("opp_seen", np.zeros(n))
        out["opponent_detected_share"] = float(np.mean(opp > 0.5)) if n else None
        # The whole chain on one frame: grabbed -> its position received over ROS (by matching the
        # position message to the vision row published just before it)
        if len(run.pos_all_t) and n:
            i = np.searchsorted(v["t_out"], run.pos_all_t) - 1
            okm = (i >= 0) & (run.pos_all_t - v["t_out"][np.clip(i, 0, None)] < 0.02)
            out["grab_to_received_s"] = _stats(run.pos_all_t[okm] - v["t_grab"][i[okm]])
    return out


# ─── Putting it together ──────────────────────────────────────────────────

def _med(values):
    values = [x for x in values if x is not None and np.isfinite(x)]
    return float(np.median(values)) if values else None


def analyse(run_dir):
    """The whole report of one run as a dict (also written to robot_report.json)."""
    run = load(run_dir)
    ms = maneuvers(run)
    rows, turns, speed, spins = [], [], {}, []
    for m in ms:
        d = describe_drive(run, m)
        row = dict(name=m.name, t=m.t - (ms[0].t if ms else 0.0), kind=d.kind, stop=m.stop, aborted=m.aborted,
                   throttle=round(d.throttle, 3), turn=round(d.turn, 3))
        rows.append(row)
        if m.aborted or d.kind in ("still", "doublet") or d.t_on is None:
            continue
        if d.kind == "throttle":
            cams = {"grab": run.grab, "arrival": run.pos}
            seen = {}
            for clock, track in cams.items():
                if track is None:
                    continue
                r = track_motion(*track, d, m)
                if r is None:
                    continue
                seen[clock] = r
                row[f"start_{clock}_s"], row[f"start_{clock}_err"] = r.start.t - d.t_on, r.start.err
                if r.stop is not None:
                    row[f"stop_{clock}_s"], row[f"stop_{clock}_err"] = r.stop.t - d.t_stop, r.stop.err
            if seen:
                r = seen.get("grab") or seen["arrival"]
                row["travel_ft"] = r.travel
                if r.steady is not None:
                    row["speed_fts"], row["speed_err"], row["speeding_up"] = r.steady, r.steady_err, r.speeding_up
                row["to_speed_s"] = settle(r.start, 0.9)
                if r.stop is not None:
                    row["to_rest_s"] = settle(r.stop, 0.95)
                    row["stop_ft"] = r.stop_ft
                    row["stopped_after_s"] = r.stop.t + settle(r.stop, 0.95) - d.t_stop
                lvl = round(abs(d.throttle), 2)
                if r.steady is not None and m.stop == "zero":
                    speed.setdefault((lvl, "fwd" if d.throttle > 0 else "rev"), []).append(
                        dict(speed=r.steady, err=r.steady_err, up=r.speeding_up, to_speed=settle(r.start, 0.9), to_rest=row.get("to_rest_s"),
                             stop_ft=row.get("stop_ft")))
            near = seen["arrival"].start.t if "arrival" in seen else None
            k = imu_motion(run, d, m, near)
            if k is not None:
                row["start_imu_s"], row["start_imu_err"] = k.t - d.t_on, k.err
            if m.stop == "override":
                row["press_to_heard_s"] = (m.heard - m.press) if (m.heard is not None and m.press is not None) else None
        elif d.kind == "spin":
            g = gyro_motion(run, d, m)
            if g is not None and g.start is not None:
                row["start_imu_s"], row["start_imu_err"] = g.start.t - d.t_on, g.start.err
                if g.stop is not None:
                    row["stop_imu_s"], row["stop_imu_err"] = g.stop.t - d.t_stop, g.stop.err
                if g.rate is not None:
                    row["yaw_rps"] = g.rate
                    spins.append(dict(turn=d.turn, rate=g.rate))
        elif d.kind == "arc":
            g = gyro_motion(run, d, m)
            imu_rate = g.rate if g is not None else None
            ct = camera_turn(run, d, m)
            cam_rate, cam_err = (ct.rate, ct.err) if ct is not None else (None, None)
            row.update(yaw_rps=imu_rate, camera_yaw_rps=cam_rate, camera_yaw_err=cam_err)
            turns.append(dict(name=m.name, turn=d.turn, imu=imu_rate, camera=cam_rate, camera_err=cam_err))

    rep = dict(run=str(run.dir), name=run.name, source=run.meta.get("source"), limits_in_run=run.limits,
               maneuvers=rows, camera=camera_stats(run, ms))
    errors = {}

    def pick(out, key, sel=lambda r: True):
        """Median of ``key`` over the maneuvers sel() takes, under the name ``out``; its uncertainty
        (from each knee's err) goes to errors[out]."""
        got = [r for r in rows if sel(r) and r.get(key) is not None and np.isfinite(r[key])]
        if not got:
            return None
        errs = [r[key[:-2] + "_err"] for r in got if r.get(key[:-2] + "_err") is not None]
        if errs:                # not divided by sqrt(n): what noise does to a knee is the same every time
            errors[out] = float(np.median(errs))
        return float(np.median([r[key] for r in got]))

    plain = lambda r: r["stop"] == "zero" and r["kind"] == "throttle"
    by = lambda stop: (lambda r: r["stop"] == stop)
    tm = rep["timing"] = {}
    tm["start_arrival_s"] = pick("start_arrival_s", "start_arrival_s", plain)
    tm["start_grab_s"] = pick("start_grab_s", "start_grab_s", plain)
    tm["start_imu_s"] = pick("start_imu_s", "start_imu_s", lambda r: r["kind"] in ("throttle", "spin") and r["stop"] == "zero")
    tm["stop_arrival_s"] = pick("stop_arrival_s", "stop_arrival_s", plain)
    tm["stop_grab_s"] = pick("stop_grab_s", "stop_grab_s", plain)
    tm["stop_imu_s"] = pick("stop_imu_s", "stop_imu_s", lambda r: r["kind"] == "spin")
    for stop, name in (("silence", "failsafe"), ("override", "override")):
        clock = "grab" if any(r.get("stop_grab_s") is not None for r in rows if r["stop"] == stop) else "arrival"
        tm[f"{name}_slowing_s"] = pick(f"{name}_slowing_s", f"stop_{clock}_s", by(stop))
        tm[f"{name}_stopped_s"] = pick(f"{name}_stopped_s", "stopped_after_s", by(stop))
        tm[f"{name}_ft"] = pick(f"{name}_ft", "stop_ft", by(stop))
    tm["override_heard_s"] = pick("override_heard_s", "press_to_heard_s", by("override"))
    if tm["start_grab_s"] is None and tm["start_arrival_s"] is not None:
        # No grab clock: take the camera's own delay out of the arrival-clock number if it is known
        vis = (rep["camera"].get("grab_to_received_s") or {}).get("p50")
        tm["act_estimate_s"] = tm["start_arrival_s"] - vis if vis is not None else None
        if vis is not None and "start_arrival_s" in errors:
            errors["act_estimate_s"] = errors["start_arrival_s"]
    else:
        tm["act_estimate_s"] = tm["start_grab_s"]
        if "start_grab_s" in errors:
            errors["act_estimate_s"] = errors["start_grab_s"]
    tm["camera_minus_imu_s"] = (tm["start_arrival_s"] - tm["start_imu_s"]
                                if tm["start_arrival_s"] is not None and tm["start_imu_s"] is not None else None)
    if tm["camera_minus_imu_s"] is not None:
        errors["camera_minus_imu_s"] = math.hypot(errors.get("start_arrival_s", 0.0), errors.get("start_imu_s", 0.0))
    rep["timing_err"] = errors
    rep["speed"] = {f"{way} {lvl:g}": dict(speed_fts=_med([e["speed"] for e in v]),
                                          speed_err=(lambda errs: _med(errs) / math.sqrt(len(errs)) if errs else None)(
                                              [e["err"] for e in v if e["err"] is not None]),
                                          to_speed_s=_med([e["to_speed"] for e in v]),
                                          to_rest_s=_med([e["to_rest"] for e in v]), stop_ft=_med([e["stop_ft"] for e in v]),
                                          speeding_up=sum(bool(e["up"]) for e in v), n=len(v))
                    for (lvl, way), v in sorted(speed.items())}
    rep["spins"] = spins
    rep["turns"] = turns
    rep["checks"] = checks(rep, run)
    rep["suggest"] = dict(cmd_lag_s=round(tm["act_estimate_s"] + 0.1, 2) if tm.get("act_estimate_s") is not None else None)
    return rep


def _grade(value, limit, low=False):
    warn, fail = limit
    if value is None:
        return "NOT RUN"
    if low:
        return "PASS" if value >= warn else "WARN" if value >= fail else "FAIL"
    return "PASS" if value <= warn else "WARN" if value <= fail else "FAIL"


def checks(rep, run):
    """[(check, value, unit, limits text, status, what it means)]."""
    tm, cam, out, err = rep["timing"], rep["camera"], [], rep["timing_err"]

    def add(name, value, unit, key, why, low=False, err=None):
        warn, fail = LIMITS[key]
        rel = ">=" if low else "<="
        out.append(dict(check=name, value=value, err=err, unit=unit, status=_grade(value, LIMITS[key], low),
                        limit=f"pass {rel} {warn:g}, warn {rel} {fail:g}", why=why))

    add("command -> position shows it moving", tm["start_arrival_s"], "s", "loop_s",
        f"the whole loop the policy lives with; it was trained for at most {LIMITS['loop_s'][0]:g} s. "
        "About 1.1 s means the PPM output's queue (docs/state_machine.md bug 1)", err=err.get("start_arrival_s"))
    add("command -> treads (grab clock)" if tm["start_grab_s"] is not None else "command -> treads (estimate)",
        tm["act_estimate_s"], "s", "act_s",
        "PPM output, transmitter, radio, ESCs (and about a frame of camera exposure). Set cmd_lag_s from it",
        err=err.get("act_estimate_s"))
    grab = tm["stop_grab_s"] is not None
    add("stop command -> slowing", tm["stop_grab_s"] if grab else tm["stop_arrival_s"], "s",
        "act_s", "as above, for a zero command" + ("" if grab else " (as received: includes the camera's delay)"),
        err=err.get("stop_grab_s" if grab else "stop_arrival_s"))
    add("commands stop -> slowing (failsafe)", tm["failsafe_slowing_s"], "s", "failsafe_s",
        f"the PPM output centres the sticks {SILENCE_S:g} s after the last command, then the same chain",
        err=err.get("failsafe_slowing_s"))
    add("OVERRIDE pressed -> slowing", tm["override_slowing_s"], "s", "override_s", err=err.get("override_slowing_s"), why=
        "dashboard -> /nemesis/override -> channel_mux sends the driver's (centred) sticks. Between the two "
        "limits: nothing came through the mux and the PPM failsafe stopped it (is the radio reader running?)")
    rate = cam.get("position_rate_hz")
    add("positions per second", rate, "Hz", "rate_min", "the pilot and the policy step every 0.03 s", low=True)
    stale = float(rep["limits_in_run"].get("stale_s", LIMITS["gap_s"][1]))
    out.append(dict(check="longest gap in Nemesis fixes during a maneuver", value=cam.get("longest_gap_s"), unit="s",
                    status=_grade(cam.get("longest_gap_s"), (LIMITS["gap_s"][0], stale)),
                    limit=f"pass <= {LIMITS['gap_s'][0]:g}, warn <= {stale:g} (stale_s)",
                    why="a gap longer than stale_s stops the pilot (and the policy after 1 s)"))
    add("frame grabbed -> positions published (95 %)", (cam.get("vision_latency_s") or {}).get("p95"), "s",
        "vision_p95_s", "detector, homography and tracker (dashboard's vision.csv)")
    add("position scatter at rest", cam.get("noise_ft"), "ft", "noise_ft", "camera, detector and homography noise")
    add("frames with Nemesis detected", cam.get("nemesis_detected_share"), "share", "detect_min",
        "of the frames the detector processed (the robot must stay in view)", low=True)
    add("frames with an 'opponent' (robot alone)", cam.get("opponent_detected_share"), "share", "phantom",
        "a phantom opponent becomes /opponent/centroid; only meaningful when nothing else was on the floor")
    # Turning: the command, the IMU and the camera must agree on which way the robot turned
    for tr in rep["turns"]:
        want = 1 if tr["turn"] > 0 else -1
        imu = None if tr["imu"] is None else (1 if tr["imu"] > 0 else -1)
        # the camera counts only if its turn is clearly not zero
        clear = tr["camera"] is not None and abs(tr["camera"]) > 2 * (tr.get("camera_err") or 0.0)
        cam_s = None if not clear else (1 if tr["camera"] > 0 else -1)
        if cam_s is None and imu is None:
            status, why = "NOT RUN", "neither the IMU nor the camera saw the turn clearly"
        elif cam_s in (want, None) and imu in (want, None):
            status, why = "PASS", "the robot turned the way it was told" + (
                f"; camera/IMU turn rate {tr['camera'] / tr['imu']:.2f}" if cam_s and imu else "")
        elif cam_s == want and imu == -want:
            status, why = "FAIL", "the IMU reads this turn backwards: gyro_sign (settings.yaml) and the policy's yaw sign"
        elif cam_s == -want and imu == want:
            status, why = "FAIL", "the camera frame is mirrored: arena points clockwise, or y_down wrong (bug 3)"
        elif cam_s == -want and imu == -want:
            status, why = "FAIL", "IMU and camera agree it turned the other way: tread channels swapped or a mixer sign"
        elif imu is None:
            status, why = "FAIL", ("the camera saw the turn the other way: its frame is mirrored (arena points "
                                   "clockwise, or y_down wrong, bug 3), or the robot turns the wrong way: watch it")
        else:
            status, why = "FAIL", "the IMU saw the turn the other way (the camera did not see it): gyro_sign, or the robot"
        val = tr["imu"] if tr["imu"] is not None else tr["camera"]
        out.append(dict(check=f"turn direction, {tr['name']} (turn {tr['turn']:+.2f})", value=val, unit="rad/s",
                        status=status, limit="sign of the command", why=why))
    return out


# ─── Writing it down ──────────────────────────────────────────────────────

def _f(x, fmt="{:.3f}", none="-"):
    return none if x is None or (isinstance(x, float) and not np.isfinite(x)) else fmt.format(x)


def write_report(rep, folder):
    folder = Path(folder)
    (folder / "robot_report.json").write_text(json.dumps(rep, indent=2, default=float) + "\n")
    tm, cam, err = rep["timing"], rep["camera"], rep["timing_err"]
    pm = lambda key: _f(tm[key]) + ("" if tm[key] is None or key not in err else f" ± {err[key]:.3f}")
    lines = [f"# Robot checks: {rep['name']}", "",
             f"Source: {rep.get('source') or '?'}. Made by `SIM2REAL/robot_report.py` from the run folder; "
             "numbers are medians over the maneuvers that show them. Limits are in `LIMITS` at the top of the script.", "",
             "## Checks", "", "| | check | value | limit | what it means |", "|---|---|---|---|---|"]
    for c in rep["checks"]:
        unit = "" if c["unit"] == "share" else f" {c['unit']}"
        value = _f(c["value"], "{:.1%}" if c["unit"] == "share" else "{:.3f}") + ("" if c["value"] is None else unit)
        if c.get("err") is not None and c["value"] is not None:
            value += f" ± {c['err']:.3f}"
        lines.append(f"| **{c['status']}** | {c['check']} | {value} | {c['limit']} | {c['why']} |")
    lag = rep["suggest"]["cmd_lag_s"]
    lines += ["", f"Suggested `cmd_lag_s` for `SIM2REAL/settings.yaml`: **{_f(lag, '{:.2f}')}** "
              "(command -> treads plus 0.1 s)." if lag is not None else "", "",
              "## Timing (s)", "",
              "| | camera, grab clock | camera, as received | IMU |", "|---|---|---|---|",
              f"| command -> starts moving | {pm('start_grab_s')} | {pm('start_arrival_s')} | {pm('start_imu_s')} |",
              f"| zero command -> starts slowing | {pm('stop_grab_s')} | {pm('stop_arrival_s')} | {pm('stop_imu_s')} (spins) |",
              "", "± is how well the data pin the moment (noise, and a slow rise that could start earlier or later).",
              "", f"Camera minus IMU on the same start: {pm('camera_minus_imu_s')} s "
              "(how much later the camera reports a move than the IMU does).", "",
              "| stop | -> slowing | -> at rest (95 %) | distance after slowing began |", "|---|---|---|---|",
              f"| commands stop (failsafe) | {pm('failsafe_slowing_s')} | {_f(tm['failsafe_stopped_s'])} | {_f(tm['failsafe_ft'], '{:.2f} ft')} |",
              f"| OVERRIDE pressed (heard on ROS after {_f(tm['override_heard_s'])} s) | {pm('override_slowing_s')} | "
              f"{_f(tm['override_stopped_s'])} | {_f(tm['override_ft'], '{:.2f} ft')} |", ""]
    if rep["speed"]:
        lines += ["## Speed", "", "| throttle | steady speed | | up to speed (90 %) | stopping (95 %) | stopping distance | runs |",
                  "|---|---|---|---|---|---|---|"]
        for key, s in rep["speed"].items():
            spd = _f(s['speed_fts'], '{:.2f}') + ("" if s.get("speed_err") is None else f" ± {s['speed_err']:.2f}") + " ft/s"
            if s.get("speeding_up"):
                spd += f" (still speeding up in {s['speeding_up']} of {s['n']}: at least this)"
            lines.append(f"| {key} | {spd} | {_f(s['speed_fts'] and s['speed_fts'] * MPH, '{:.1f} mph')} "
                         f"| {_f(s['to_speed_s'], '{:.2f} s')} | {_f(s['to_rest_s'], '{:.2f} s')} | {_f(s['stop_ft'], '{:.2f} ft')} | {s['n']} |")
        lines.append("")
    if rep["spins"]:
        lines += ["Spins (gyro): " + ", ".join(f"turn {s['turn']:+.2f}: {s['rate']:+.2f} rad/s" for s in rep["spins"]), ""]
    lines += ["## Camera", "", "| | |", "|---|---|"]
    cfg = cam.get("config") or {}
    if cfg:
        lines.append(f"| settings (camera.json) | model {cfg.get('model')}, {cfg.get('imgsz')} px, capture {cfg.get('capture_fps')} FPS, "
                     f"frame {cfg.get('frame_size')} |")
    st = lambda key, scale=1000.0, unit="ms": (lambda s: "-" if not s else
                                                f"{s['p50'] * scale:.1f} / {s['p95'] * scale:.1f} / {s['max'] * scale:.1f} {unit}")(cam.get(key))
    lines += [f"| camera frame rate (frames.csv) | {_f(cam.get('camera_fps'), '{:.1f} FPS')}, {cam.get('frame_gaps', '-')} gaps |",
              f"| frames the detector processed | {_f(cam.get('vision_fps'), '{:.1f} FPS')}, {_f(cam.get('frames_skipped_share'), '{:.1%}')} skipped |",
              f"| grabbed -> published, median / 95 % / max | {st('vision_latency_s')} |",
              f"| grabbed -> received over ROS | {st('grab_to_received_s')} |",
              f"| ROS delivery (received - stamp) | {st('ros_delivery_s')} |",
              f"| positions per second | {_f(cam.get('position_rate_hz'), '{:.1f}')} (interval {st('position_interval_s')}) |",
              f"| coasted (not a detection) | {_f(cam.get('coasting_share'), '{:.1%}')} |",
              f"| Nemesis detected | {_f(cam.get('nemesis_detected_share'), '{:.1%}')}, confidence {_f(cam.get('nemesis_conf_p50'), '{:.2f}')} |",
              f"| an 'opponent' detected | {_f(cam.get('opponent_detected_share'), '{:.1%}')} |",
              f"| scatter at rest | {_f(cam.get('noise_ft'), '{:.3f} ft')} |", "",
              "## Each maneuver", "",
              "| maneuver | kind | stop | start: grab / received / IMU | stop: grab / received | speed | travel |",
              "|---|---|---|---|---|---|---|"]
    for r in rep["maneuvers"]:
        if r["aborted"]:
            lines.append(f"| {r['name']} | {r['kind']} | {r['stop']} | aborted | | | |")
            continue
        lines.append(f"| {r['name']} | {r['kind']} | {r['stop']} | {_f(r.get('start_grab_s'))} / {_f(r.get('start_arrival_s'))} / "
                     f"{_f(r.get('start_imu_s'))} | {_f(r.get('stop_grab_s'))} / {_f(r.get('stop_arrival_s'))} | "
                     f"{_f(r.get('speed_fts'), '{:.2f} ft/s')} | {_f(r.get('travel_ft'), '{:.1f} ft')} |")
    (folder / "robot_report.md").write_text("\n".join(lines) + "\n")
    return folder / "robot_report.md"


# What a comparison of runs shows, one row each: (label, getter)
COMPARE = [
    ("camera model / px / capture FPS", lambda r: "{} / {} / {}".format(*(
        (r["camera"].get("config") or {}).get(k, "-") for k in ("model", "imgsz", "capture_fps")))),
    ("camera FPS (frames.csv)", lambda r: _f(r["camera"].get("camera_fps"), "{:.1f}")),
    ("detector FPS", lambda r: _f(r["camera"].get("vision_fps"), "{:.1f}")),
    ("grabbed -> published, median ms", lambda r: _f(((r["camera"].get("vision_latency_s") or {}).get("p50") or math.nan) * 1000, "{:.1f}")),
    ("grabbed -> published, 95 % ms", lambda r: _f(((r["camera"].get("vision_latency_s") or {}).get("p95") or math.nan) * 1000, "{:.1f}")),
    ("positions per second", lambda r: _f(r["camera"].get("position_rate_hz"), "{:.1f}")),
    ("longest gap in fixes, s", lambda r: _f(r["camera"].get("longest_gap_s"), "{:.2f}")),
    ("scatter at rest, ft", lambda r: _f(r["camera"].get("noise_ft"), "{:.3f}")),
    ("Nemesis detected", lambda r: _f(r["camera"].get("nemesis_detected_share"), "{:.1%}")),
    ("'opponent' detected", lambda r: _f(r["camera"].get("opponent_detected_share"), "{:.1%}")),
    ("command -> position shows moving, s", lambda r: _f(r["timing"]["start_arrival_s"])),
    ("command -> treads, s", lambda r: _f(r["timing"]["act_estimate_s"])),
    ("command -> IMU sees it, s", lambda r: _f(r["timing"]["start_imu_s"])),
    ("camera minus IMU, s", lambda r: _f(r["timing"]["camera_minus_imu_s"])),
    ("failsafe -> slowing, s", lambda r: _f(r["timing"]["failsafe_slowing_s"])),
    ("OVERRIDE -> slowing, s", lambda r: _f(r["timing"]["override_slowing_s"])),
]


def compare(reports, path):
    names = [r["name"] for r in reports]
    keys = sorted({k for r in reports for k in r["speed"]})
    lines = ["# Robot checks compared", "", "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for label, get in COMPARE:
        lines.append(f"| {label} | " + " | ".join(get(r) for r in reports) + " |")
    for key in keys:
        lines.append(f"| speed {key}, ft/s | " + " | ".join(_f((r["speed"].get(key) or {}).get("speed_fts"), "{:.2f}")
                                                         for r in reports) + " |")
    lines += ["", "| check | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for name in dict.fromkeys(c["check"] for r in reports for c in r["checks"]):
        cells = []
        for r in reports:
            c = next((c for c in r["checks"] if c["check"] == name), None)
            cells.append("-" if c is None else c["status"])
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    Path(path).write_text("\n".join(lines) + "\n")
    return path


# ─── Self-test: made-up runs with known numbers ───────────────────────────

# The checks session as test_pilot.py plays it, plus a few speed steps, as maneuvers.py has them:
# (name, kind, throttle, turn, hold_s, tail_s, stop)
SELFTEST_PLAN = [
    ("still", "still", 0.0, 0.0, 2.01, 0.0, "zero"),
    ("latency_fwd", "step", 0.3, 0.0, 1.02, 2.01, "zero"), ("latency_rev", "step", -0.3, 0.0, 1.02, 2.01, "zero"),
    ("latency_fwd", "step", 0.3, 0.0, 1.02, 2.01, "zero"), ("latency_rev", "step", -0.3, 0.0, 1.02, 2.01, "zero"),
    ("failsafe_stop", "step", 0.3, 0.0, 1.02, 2.52, "silence"), ("override_stop", "step", -0.3, 0.0, 1.02, 2.52, "override"),
    ("turn_check_ccw", "arc", 0.3, 0.3, 1.02, 1.5, "zero"), ("turn_check_cw", "arc", 0.3, -0.3, 1.02, 1.5, "zero"),
    ("step_fwd_0.6", "step", 0.6, 0.0, 1.5, 1.5, "zero"), ("step_rev_0.6", "step", -0.6, 0.0, 1.5, 1.5, "zero"),
    ("spin_ccw_0.6", "spin", 0.0, 0.6, 1.5, 1.5, "zero"),
    ("still", "still", 0.0, 0.0, 2.01, 0.0, "zero"),
]

CASES = {
    # a healthy robot and camera
    "healthy": dict(act_lag=0.06, glass=0.015, vision=0.022, ros=0.002, imu_lag=0.03, heard=0.04, v_full=15.5,
                    tau=0.18, a_max=40.0, yaw_full=7.0, tau_yaw=0.12, noise=0.06, fps=70.0, drop=0.01, mirror=False,
                    phantom=0.0, gap=None, vision_csv=True, imu=True, imu_mount=0.7, reverse=0.9),
    # the PPM output's 1.1 s queue (docs/state_machine.md bug 1)
    "ppm_queue": dict(act_lag=1.12, glass=0.015, vision=0.022, ros=0.002, imu_lag=0.03, heard=0.04, v_full=15.5,
                      tau=0.18, a_max=40.0, yaw_full=7.0, tau_yaw=0.12, noise=0.06, fps=70.0, drop=0.01, mirror=False,
                      phantom=0.0, gap=None, vision_csv=True, imu=True, imu_mount=-1.2, reverse=0.9),
    # mirrored arena frame, a noisy camera with a gap and phantom opponents, a slow detector,
    # traction-limited starts; no vision.csv (an older dashboard) and no IMU
    "bad_camera": dict(act_lag=0.08, glass=0.02, vision=0.085, ros=0.003, imu_lag=0.03, heard=0.04, v_full=12.0,
                       tau=0.10, a_max=12.0, yaw_full=6.0, tau_yaw=0.15, noise=0.22, fps=50.0, drop=0.08, mirror=True,
                       phantom=0.03, gap=0.6, vision_csv=False, imu=False, imu_mount=0.0, reverse=0.8),
}


def make_run(folder, truth, seed=0):
    """A run folder (README format, plus vision.csv, frames.csv and camera.json as the dashboard
    writes them) for a made-up robot with known delays. Its model is not the simulator's: speed
    and yaw rate follow the command through a first-order lag with an acceleration cap, so the
    knee fit is tested on a shape it does not assume."""
    rng = np.random.default_rng(seed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    k = HALF_TRACK_FT * YAW_RATE_MAX / V_MAX_FT
    T0, dt = 1.8e9, 0.002
    # The command stream: (time, left, right), and the events
    cmds, events, plan_meta = [], [], []
    clock = 2.0
    for name, kind, thr, trn, hold, tail, stop in SELFTEST_PLAN:
        lead = 0.0 if kind == "still" else 0.51
        start = clock
        events.append((start, "maneuver_start", name, ""))
        plan_meta.append(dict(name=name, kind=kind, throttle=thr, turn=trn, hold_s=hold, tail_s=tail, lead_s=lead,
                              stop=stop, t_start=T0 + start))
        n_lead, n_hold, n_tail = (int(round(x / CTRL_DT)) for x in (lead, hold, tail))
        scale = max(1.0, abs(thr) + k * abs(trn))
        left, right = (thr - k * trn) / scale, (thr + k * trn) / scale
        t = start
        for i in range(n_lead + n_hold + n_tail):
            on = n_lead <= i < n_lead + n_hold
            if kind == "still" or (not on and stop != "zero" and i >= n_lead + n_hold):
                t += CTRL_DT
                continue
            cmds.append((t + rng.uniform(-0.001, 0.001), left if on else 0.0, right if on else 0.0, "pilot"))
            t += CTRL_DT
        end = start + (n_lead + n_hold + n_tail) * CTRL_DT
        if stop == "override":
            press = start + (n_lead + n_hold) * CTRL_DT
            heard = press + truth["heard"]
            events += [(press, "override_press", name, ""), (heard, "override_on", "", ""),
                       (heard + 0.001, "maneuver_end", name, "")]
            # channel_mux forwards the driver's centred sticks at 200 Hz until the driver gives it back
            cmds += [(heard + 0.005 * j, 0.0, 0.0, "mux") for j in range(int(3.5 / 0.005))]
            events.append((heard + 3.5, "override_off", "", ""))
            end = heard + 3.6
        else:
            events.append((end, "maneuver_end", name, ""))
        clock = end + 3.0
    cmds.sort()
    ct = np.array([c[0] for c in cmds])
    cl = np.array([c[1] for c in cmds])
    cr = np.array([c[2] for c in cmds])

    # The robot: treads = the last command that has arrived act_lag ago, centred after SILENCE_S of silence
    tt = np.arange(0.0, clock + 1.0, dt)
    i = np.searchsorted(ct, tt - truth["act_lag"], side="right") - 1
    live = (i >= 0) & (tt - truth["act_lag"] - ct[np.clip(i, 0, None)] <= SILENCE_S)
    L, R = np.where(live, cl[np.clip(i, 0, None)], 0.0), np.where(live, cr[np.clip(i, 0, None)], 0.0)
    thr, trn = (L + R) / 2, (R - L) / (2 * k)
    v_target = truth["v_full"] * np.where(thr < 0, truth["reverse"], 1.0) * thr
    w_target = truth["yaw_full"] * trn
    v, w, h = np.zeros_like(tt), np.zeros_like(tt), np.zeros_like(tt)
    x, y = np.zeros_like(tt), np.zeros_like(tt)
    x[0], y[0], h[0] = 20.0, 22.0, 0.4
    for n in range(1, len(tt)):
        dv = np.clip((v_target[n - 1] - v[n - 1]) / truth["tau"], -truth["a_max"], truth["a_max"])
        v[n] = v[n - 1] + dv * dt
        w[n] = w[n - 1] + (w_target[n - 1] - w[n - 1]) / truth["tau_yaw"] * dt
        h[n] = h[n - 1] + w[n] * dt
        x[n] = x[n - 1] + v[n] * math.cos(h[n]) * dt
        y[n] = y[n - 1] + v[n] * math.sin(h[n]) * dt
    acc = np.gradient(v, dt)

    # The camera: a frame shows the robot "glass" s before it is grabbed; the detector takes "vision"
    # s; the position reaches the recorder "ros" s later. Mirrored: y runs the other way.
    tg = np.arange(0.5, clock, 1.0 / truth["fps"])
    tg = tg + rng.uniform(-0.0005, 0.0005, len(tg))
    xs, ys = np.interp(tg - truth["glass"], tt, x), np.interp(tg - truth["glass"], tt, y)
    if truth["mirror"]:
        ys = 48.0 - ys
    xs, ys = xs + rng.normal(0, truth["noise"], len(tg)), ys + rng.normal(0, truth["noise"], len(tg))
    lat = truth["vision"] + rng.exponential(0.004, len(tg))
    seen = rng.random(len(tg)) > truth["drop"]
    if truth["gap"]:                                       # the robot lost for a while, in the middle of a maneuver
        mid = [e[0] for e in events if e[1] == "maneuver_start" and e[2] == "step_fwd_0.6"][0] + 1.2
        seen &= ~((tg > mid) & (tg < mid + truth["gap"]))
    opp = rng.random(len(tg)) < truth["phantom"]
    pos, vis, last = [], [], None
    for j, g in enumerate(tg):
        out = g + lat[j]
        if seen[j]:
            last = (xs[j], ys[j])
        if last is not None:
            pos.append((T0 + out + truth["ros"], T0 + out, last[0], last[1], 0 if seen[j] else 1))
        nem = f"{500 + xs[j] * 20:.1f},{400 + ys[j] * 20:.1f},{xs[j]:.3f},{ys[j]:.3f},1,0.91" if seen[j] else \
            (f",,{last[0]:.3f},{last[1]:.3f},0," if last else ",,,,,")
        op = "900.0,300.0,40.000,10.000,1,0.41" if opp[j] else ",,,,,"
        vis.append(f"{T0 + g:.6f},{T0 + out:.6f},{j},{int(seen[j]) + int(opp[j])},{nem},{op}")

    def write(name, header, rows):
        with open(folder / name, "w", newline="") as f:
            w_ = csv.writer(f)
            w_.writerow(header)
            w_.writerows(rows)
    write("commands.csv", ["t", "left", "right", "blade", "arm"], [(f"{T0 + a:.6f}", f"{l_:.5f}", f"{r_:.5f}", "-1.0", "0.0")
                                                                  for a, l_, r_, _ in cmds])
    write("events.csv", ["t", "event", "maneuver", "detail"], [(f"{T0 + a:.6f}", e, m, d_) for a, e, m, d_ in sorted(events)])
    write("position.csv", ["t", "t_stamp", "x_ft", "y_ft", "coasting"], sorted(pos))
    write("opponent.csv", ["t", "t_stamp", "x_ft", "y_ft", "coasting"], [])
    if truth["imu"]:
        ti = np.arange(0.5, clock, 0.02)
        hm = truth["imu_mount"]                            # the IMU is not mounted square: its axes are turned
        al = np.interp(ti, tt, acc) * 0.3048
        ac = np.interp(ti, tt, v * w) * 0.3048
        ax, ay = al * math.cos(hm) + ac * math.sin(hm), -al * math.sin(hm) + ac * math.cos(hm)
        rows = [(f"{T0 + a + truth['imu_lag']:.6f}", f"{T0 + a + truth['imu_lag'] - 0.001:.6f}",
                 f"{np.interp(a, tt, h) + 1.0 + rng.normal(0, 0.01):.5f}",
                 f"{np.interp(a, tt, w) + rng.normal(0, 0.05):.5f}",
                 f"{ax_ + rng.normal(0, 0.3):.4f}", f"{ay_ + rng.normal(0, 0.3):.4f}")
                for a, ax_, ay_ in zip(ti, ax, ay)]
        write("imu.csv", ["t", "t_stamp", "yaw_rad", "gyro_z", "accel_x", "accel_y"], rows)
    else:
        write("imu.csv", ["t", "t_stamp", "yaw_rad", "gyro_z", "accel_x", "accel_y"], [])
    if truth["vision_csv"]:
        (folder / "vision.csv").write_text(
            "t_grab,t_out,seq,n_det,nem_px,nem_py,nem_x,nem_y,nem_seen,nem_conf,opp_px,opp_py,opp_x,opp_y,opp_seen,opp_conf\n"
            + "\n".join(vis) + "\n")
        write("frames.csv", ["frame", "t"], [(j, f"{T0 + g:.6f}") for j, g in enumerate(tg)])
        (folder / "camera.json").write_text(json.dumps(dict(model="YOLO_models/all_fixes_1280.pt", imgsz=1280,
                                                            capture_fps=truth["fps"], frame_size=[1920, 1440])))
    (folder / "meta.json").write_text(json.dumps(dict(
        name=folder.name, started=T0, source="selftest", arena_ft=[48, 48], maneuvers=plan_meta,
        mixer=dict(half_track_ft=HALF_TRACK_FT, tread_k=k), limits=dict(stale_s=0.5), truth=truth), indent=2))


def selftest(keep=None, seed=0):
    """Each case: write a made-up run, report it, and check the report against what was put in."""
    base = Path(keep) if keep else Path(tempfile.mkdtemp(prefix="robot_report_selftest_"))
    fails, reports = [], []

    def near(label, got, want, tol, err=None):
        """got must be within tol of want, or within 2.5 times the uncertainty the report gives it."""
        tol = max(tol, 2.5 * err) if err is not None else tol
        ok = got is not None and abs(got - want) <= tol
        print(f"  {'ok  ' if ok else 'FAIL'} {label:44s} {_f(got):>8s}   want {want:.3f} +- {tol:.3f}"
              + (f"  (reported ± {err:.3f})" if err is not None else ""))
        if not ok:
            fails.append(f"{case}: {label}")

    def status(label, rep, check_start, want):
        got = [c["status"] for c in rep["checks"] if c["check"].startswith(check_start)]
        ok = bool(got) and all(g == want for g in got)
        print(f"  {'ok  ' if ok else 'FAIL'} {label:44s} {', '.join(got) or 'missing':>8s}   want {want}")
        if not ok:
            fails.append(f"{case}: {label}")

    for n, (case, truth) in enumerate(CASES.items()):
        folder = base / case
        make_run(folder, truth, seed=seed + n)
        rep = analyse(folder)
        write_report(rep, folder)
        reports.append(rep)
        tm, cam, err = rep["timing"], rep["camera"], rep["timing_err"]
        print(f"\n=== {case} ===")
        loop = truth["act_lag"] + truth["glass"] + truth["vision"] + 0.004 + truth["ros"]
        near("command -> position shows it moving (s)", tm["start_arrival_s"], loop, 0.035, err.get("start_arrival_s"))
        near("zero command -> slowing, received (s)", tm["stop_arrival_s"], loop, 0.04, err.get("stop_arrival_s"))
        near("failsafe: last command -> slowing (s)", tm["failsafe_slowing_s"],
             SILENCE_S + truth["act_lag"] + truth["glass"] + (0.0 if truth["vision_csv"] else truth["vision"] + 0.004 + truth["ros"]),
             0.05, err.get("failsafe_slowing_s"))
        near("OVERRIDE: press -> slowing (s)", tm["override_slowing_s"],
             truth["heard"] + truth["act_lag"] + truth["glass"] + (0.0 if truth["vision_csv"] else truth["vision"] + 0.004 + truth["ros"]),
             0.05, err.get("override_slowing_s"))
        for way, f in (("fwd", 1.0), ("rev", truth["reverse"])):
            got = rep["speed"].get(f"{way} 0.6") or {}
            near(f"speed, throttle 0.6 {way} (ft/s)", got.get("speed_fts"), 0.6 * truth["v_full"] * f,
                 0.04 * 0.6 * truth["v_full"], got.get("speed_err"))
        near("scatter at rest (ft)", cam.get("noise_ft"), truth["noise"], 0.25 * truth["noise"] + 0.01)
        if truth["vision_csv"]:
            near("command -> treads, grab clock (s)", tm["start_grab_s"], truth["act_lag"] + truth["glass"], 0.03,
                 err.get("start_grab_s"))
            near("grabbed -> published, median (s)", (cam.get("vision_latency_s") or {}).get("p50"),
                 truth["vision"] + 0.004 * math.log(2), 0.003)
            near("camera frame rate (FPS)", cam.get("camera_fps"), truth["fps"], 0.5)
        if truth["imu"]:
            near("command -> IMU sees it (s)", tm["start_imu_s"], truth["act_lag"] + truth["imu_lag"], 0.04,
                 err.get("start_imu_s"))
            near("camera minus IMU (s)", tm["camera_minus_imu_s"], loop - truth["act_lag"] - truth["imu_lag"], 0.05,
                 err.get("camera_minus_imu_s"))
            spin = [s["rate"] for s in rep["spins"]]
            near("spin, turn 0.6 (rad/s)", spin[0] if spin else None, 0.6 * truth["yaw_full"], 0.05 * 0.6 * truth["yaw_full"])
        if case == "healthy":
            for c in rep["checks"]:
                if c["status"] != "PASS":
                    print(f"  FAIL check not passed: {c['check']}: {c['status']} ({_f(c['value'])})")
                    fails.append(f"{case}: {c['check']} {c['status']}")
            status("turn direction checks", rep, "turn direction", "PASS")
        if case == "ppm_queue":
            status("loop check fails", rep, "command -> position", "FAIL")
            status("treads check fails", rep, "command -> treads", "FAIL")
            status("failsafe check fails", rep, "commands stop", "FAIL")
            status("turn direction checks", rep, "turn direction", "PASS")
        if case == "bad_camera":
            status("mirrored frame caught", rep, "turn direction", "FAIL")
            status("gap caught", rep, "longest gap", "FAIL")
            status("noise warned", rep, "position scatter", "WARN")
            why = [c["why"] for c in rep["checks"] if c["check"].startswith("turn direction")]
            ok = why and all("mirrored" in w or "other way" in w for w in why)
            print(f"  {'ok  ' if ok else 'FAIL'} {'mirror explained':44s}")
            if not ok:
                fails.append(f"{case}: mirror not explained")
    out = compare(reports, base / "compare.md")
    text = Path(out).read_text()
    ok = all(name in text for name in CASES) and "command -> treads" in text
    print(f"\n  {'ok  ' if ok else 'FAIL'} comparison written: {out}")
    if not ok:
        fails.append("compare")
    print(f"\nreports: {base}" if keep else "")
    if not keep:
        shutil.rmtree(base)
    print("SELFTEST " + ("PASSED" if not fails else f"FAILED: {len(fails)}: " + "; ".join(fails)))
    return not fails


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="*", help="run folders (SIM2REAL/runs/<run>)")
    ap.add_argument("--compare", metavar="OUT.md", help="also write the runs side by side to this file")
    ap.add_argument("--selftest", action="store_true", help="check the measurements on made-up runs with known numbers")
    ap.add_argument("--keep", metavar="DIR", help="with --selftest: keep the made-up runs and their reports here")
    ap.add_argument("--seed", type=int, default=0, help="with --selftest: a different made-up noise (default 0)")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest(args.keep, args.seed) else 1)
    if not args.runs:
        ap.error("give a run folder, or --selftest")
    reports = []
    for folder in args.runs:
        rep = analyse(folder)
        path = write_report(rep, folder)
        reports.append(rep)
        bad = [c for c in rep["checks"] if c["status"] in ("FAIL", "WARN")]
        print(f"{folder}: {path}")
        for c in rep["checks"]:
            print(f"  {c['status']:8s}{c['check']}: {_f(c['value'])} {c['unit']}")
        if rep["suggest"]["cmd_lag_s"] is not None:
            print(f"  suggested cmd_lag_s: {rep['suggest']['cmd_lag_s']:.2f}")
        if not bad:
            print("  all checks that ran passed")
    if args.compare:
        print(f"comparison: {compare(reports, args.compare)}")


if __name__ == "__main__":
    main()
