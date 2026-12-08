"""
Turn one recorded run into the robot's numbers.

    python SIM2REAL/analyze.py SIM2REAL/runs/<run>          # writes fit.json, replay.csv, replay.png, report.md
    python SIM2REAL/analyze.py RUN --no-imu                 # ignore imu.csv
    python SIM2REAL/analyze.py RUN --numbers OTHER/fit.json # start from an earlier fit (a policy flight measures nothing itself)
    python SIM2REAL/analyze.py --selftest 1 2 3             # made-up runs with known numbers: truth against fitted

How it works, in the order it runs:

    1. Cut the run into maneuvers (events.csv) and sort each by what was
       commanded, not by its name: nothing, throttle only, turn only, both.
    2. Read the simple things straight off the data: noise while standing
       still; each throttle step as a delayed first-order lag; the steady yaw
       rate of each spin; a circle through each arc. These are the "direct"
       values in fit.json. They start the fit and are a check on it that a
       person can redo with a ruler on a plot.
    3. Fit the simulator's own drive model (plant.py) to the same data by
       least squares, each number from the maneuvers that decide it:
           spins in place (gyro)     yaw_gain, yaw, alpha, delay to the gyro
           throttle and arcs (path)  v_max, reverse, deadband, tau, grip, pull, delay to the camera,
                                     bleed, and the turn rate while driving
       The camera gives no heading, so a measured path is compared with the
       replayed one after turning the replay about the start point to fit.
       Each number's uncertainty is the larger of what the least squares says
       and how far the answer moves when one maneuver is left out.
    4. Replay every maneuver's commands through the simulator with the fitted
       numbers and with the simulator's nominal ones, from the measured start,
       and measure how far each is from the camera. Free driving (a flight of
       the policy) is replayed once and scored in 3 s stretches, each laid
       back on the camera at its start.

Without an IMU nothing that needs a gyro is estimated (spins in place, yaw
cap, yaw acceleration, IMU noise): those are "not measured". Turn rate, bleed
and pull still come from the shape of the path and are marked path-based.

fit.json: `numbers` (one entry per number: value in the simulator's terms,
sigma, quality = measured / weak / bound / not measured, the same in real
units, the direct value, how it was obtained), `plant` and `delays` (what the
replay used), `simulator` (each number against config.SAW_DR: nominal, range,
inside or not, suggested range), `replay` (errors per maneuver), `warnings`.
"""
import argparse
import csv
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from test_exports import queue_files

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plant                                                     # noqa: E402
from plant import (                                              # noqa: E402
    NOMINAL, NOMINAL_LAG, TRAINS_OVER, V_MAX_FT, YAW_RATE_MAX, A_LONG_MAX_FT, ALPHA_MAX_RPS2, SILENCE_S,
)

PRE_S, TAIL_S = 1.0, 1.5     # how much of the standing start and of the roll-out is read with each maneuver
HOLD_MIN_S = 0.25            # a command held at least this long is a "hold"
ZERO = 0.02                  # a command smaller than this is no command
MOVED_FT = 2.0               # a maneuver that travels less than this has no direction of travel
FREE_S, WARM_S = 3.0, 1.5    # free driving (a policy flight) is scored in stretches this long; its replay starts this early
NOMINAL_DELAY = NOMINAL_LAG["act_lag"] + NOMINAL_LAG["obs_lag"]
PLANT_KEYS = [k for k in NOMINAL if k != "half_track_ft"]
FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M
RAD_TO_DEG = 180.0 / math.pi
G_FT = 32.174
G_M = 9.80665

# Least squares: lowest and highest value allowed, and the step used to feel out the slope
LIMITS = dict(
    v_max=(0.05, 2.0, 0.01), reverse=(0.2, 1.5, 0.01), deadband=(0.0, 0.4, 0.005), tau=(0.005, 1.5, 0.004),
    grip=(0.05, 3.0, 0.02), pull=(-0.5, 0.5, 0.004), yaw=(0.1, 3.0, 0.01), yaw_gain=(0.1, 3.0, 0.01),
    alpha=(0.05, 8.0, 0.02), bleed=(0.0, 0.95, 0.01), d_cam=(0.0, 0.8, 0.004), d_imu=(0.0, 0.8, 0.002),
)
# What one unit is in real units, and the margin a suggested training range keeps around a measurement
REAL = dict(
    v_max=(V_MAX_FT, "ft/s"), grip=(A_LONG_MAX_FT, "ft/s^2"), yaw=(YAW_RATE_MAX, "rad/s"),
    yaw_gain=(YAW_RATE_MAX, "rad/s per unit turn"), alpha=(ALPHA_MAX_RPS2, "rad/s^2"), tau=(1.0, "s"),
)
MARGIN = dict(v_max=0.10, reverse=0.08, grip=0.20, tau=0.05, deadband=0.02, yaw=0.10, yaw_gain=0.10, alpha=0.30,
              bleed=0.10, pull=0.03, act_lag=0.02, obs_lag=0.02, lag=0.03, pos_noise=0.05, dropout=0.03, hdg_noise=0.01)

wrap = lambda a: (np.asarray(a) + math.pi) % (2 * math.pi) - math.pi
mad = lambda r: 1.4826 * float(np.median(np.abs(r - np.median(r)))) if len(r) else float("nan")


# ─── Reading a run folder ─────────────────────────────────────────────────

def read_table(path):
    """A CSV as {column: array}: floats where every value is a number,
    strings otherwise. A missing or empty file gives {}."""
    if not Path(path).exists():
        return {}
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for key in (rows[0] if rows else {}):
        col = [(r[key] or "").strip() for r in rows]
        try:
            out[key.strip()] = np.array([{"": "nan", "True": "1", "False": "0"}.get(v, v) for v in col], dtype=float)
        except ValueError:
            out[key.strip()] = np.array(col, dtype=object)
    return out


def _ensure_strict_increasing(t):
    """Make timestamps strictly increasing (guards np.gradient against burst packets with identical t)."""
    t = np.asarray(t, dtype=float).copy()
    for i in range(1, len(t)):
        if t[i] <= t[i - 1]:
            t[i] = t[i - 1] + 1e-5
    return t


def load_run(run_dir, use_imu=True):
    """Everything in a run folder, on a clock that starts at the first row."""
    d = Path(run_dir)
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    cmd, pos, ev = (read_table(d / f) for f in ("commands.csv", "position.csv", "events.csv"))
    imu = read_table(d / "imu.csv") if use_imu else {}
    if "t" not in pos or len(pos["t"]) < 5:
        raise SystemExit(f"{d}: position.csv is missing or nearly empty; nothing to analyse")
    run = SimpleNamespace(dir=d, name=d.name, meta=meta, source=meta.get("source", "?"))
    run.t0 = float(np.nanmin(pos["t"]))
    if len(cmd.get("t", [])) and np.isfinite(cmd["t"]).any():
        run.t0 = min(run.t0, float(np.nanmin(cmd["t"])))

    mixer = meta.get("mixer") or {}
    run.half_track = float(mixer.get("half_track_ft") or
                           (mixer["tread_k"] * V_MAX_FT / YAW_RATE_MAX if mixer.get("tread_k") else NOMINAL["half_track_ft"]))
    run.k = plant.tread_k(run.half_track)

    if len(cmd.get("t", [])):
        cok = np.isfinite(cmd["t"]) & np.isfinite(cmd["left"]) & np.isfinite(cmd["right"])
        order = np.argsort(cmd["t"][cok])
        run.tc = (cmd["t"][cok] - run.t0)[order]
        run.left = cmd["left"][cok][order]
        run.right = cmd["right"][cok][order]
    else:
        run.tc = run.left = run.right = np.array([])

    coasting = pos.get("coasting", np.zeros(len(pos["t"]))) > 0.5
    good = np.isfinite(pos["t"] + pos["x_ft"] + pos["y_ft"])
    run.frame_t = np.sort(pos["t"][good] - run.t0)                 # every frame, coasting or not (for the frame rate)
    keep = good & ~coasting
    if keep.sum() < 5:
        raise SystemExit(f"{d}: fewer than 5 non-coasting position fixes in position.csv "
                         f"(total={len(pos['t'])}, coasting={int(coasting.sum())}); nothing to analyse")
    order = np.argsort(pos["t"][keep])
    run.tp = (pos["t"][keep] - run.t0)[order]
    run.pxy = np.array([pos["x_ft"][keep][order], pos["y_ft"][keep][order]])
    stamp = pos.get("t_stamp", pos["t"])
    diff_p = pos["t"][keep] - stamp[keep]
    run.pos_stamp_age = float(np.nanmedian(diff_p)) if np.isfinite(diff_p).any() else 0.0
    dt_cam = np.diff(run.frame_t)
    dt_cam = dt_cam[dt_cam > 1e-5]
    run.cam_hz = float(1.0 / np.median(dt_cam)) if len(dt_cam) else float("nan")

    run.has_imu = False
    run.imu_hz = float("nan")
    run.acc_z = np.array([])
    run.imu_quat_valid_frac = 0.0
    if len(imu.get("t", [])) >= 10:
        n_imu = len(imu["t"])
        gyro = np.asarray(imu.get("gyro_z", np.full(n_imu, np.nan)), dtype=float)
        yaw = np.asarray(imu.get("yaw_rad", np.full(n_imu, np.nan)), dtype=float)
        ok = np.isfinite(imu["t"]) & (np.isfinite(gyro) | np.isfinite(yaw))
        if ok.sum() >= 10:
            order = np.argsort(imu["t"][ok])
            ti = _ensure_strict_increasing((imu["t"][ok] - run.t0)[order])
            gyro, yaw = gyro[ok][order].copy(), yaw[ok][order].copy()
            yaw_fin = np.isfinite(yaw)
            gyro_fin = np.isfinite(gyro)
            run.imu_quat_valid_frac = float(np.mean(yaw_fin))
            if yaw_fin.sum() >= 2:
                unw = np.unwrap(yaw[yaw_fin])
                yaw = np.interp(ti, ti[yaw_fin], unw)
            if gyro_fin.sum() >= 2 and np.ptp(gyro[gyro_fin]) > 1e-9:
                if not gyro_fin.all():
                    gyro = np.interp(ti, ti[gyro_fin], gyro[gyro_fin])
            elif yaw_fin.sum() >= 2:
                gyro = np.gradient(yaw, ti)
            else:
                gyro = np.zeros_like(ti)
            if yaw_fin.sum() < 2:
                yaw = np.concatenate([[0.0], np.cumsum(0.5 * (gyro[1:] + gyro[:-1]) * np.diff(ti))])
            run.ti, run.gyro, run.yaw = ti, gyro, yaw
            run.raw_gyro, run.raw_yaw = gyro.copy(), yaw.copy()
            run.acc = np.array([np.asarray(imu.get(a, np.full(n_imu, np.nan)), dtype=float)[ok][order]
                                for a in ("accel_x", "accel_y")])
            run.acc_z = np.asarray(imu.get("accel_z", np.full(n_imu, np.nan)), dtype=float)[ok][order]
            t_st = imu.get("t_stamp", imu["t"])
            diff_i = imu["t"][ok] - t_st[ok]
            run.imu_stamp_age = float(np.nanmedian(diff_i)) if np.isfinite(diff_i).any() else 0.0
            dt_i = np.diff(ti)
            dt_i = dt_i[dt_i > 1e-4]
            run.imu_hz = float(1.0 / np.median(dt_i)) if len(dt_i) else float("nan")
            run.has_imu = len(run.ti) >= 10

    run.events = [(float(t) - run.t0, str(e), str(m), str(det)) for t, e, m, det in
                  zip(ev.get("t", []), ev.get("event", []), ev.get("maneuver", []), ev.get("detail", []))
                  if np.isfinite(t)]
    run.events.sort(key=lambda e: e[0])
    return run


def command_at(run, tq):
    """Throttle and turn in force at times tq: the last command stands, and
    the treads are centred after 0.5 s of silence, as on the PPM output."""
    if not len(run.tc):
        return np.zeros_like(tq), np.zeros_like(tq)
    i = np.clip(np.searchsorted(run.tc, tq, side="right") - 1, 0, None)
    live = (tq >= run.tc[0]) & (tq - run.tc[i] <= SILENCE_S)
    return plant.unmix(run.left[i] * live, run.right[i] * live, run.k)


# ─── Maneuvers ────────────────────────────────────────────────────────────

def find_holds(g, thr, trn):
    """Stretches where a non-zero command stands still: (t_on, t_off, throttle, turn)."""
    if len(g) < 2:
        return []
    key = np.round(np.c_[thr, trn] / ZERO).astype(int)
    edges = np.r_[0, np.nonzero(np.any(np.diff(key, axis=0) != 0, axis=1))[0] + 1, len(g)]
    holds = []
    for a, b in zip(edges[:-1], edges[1:]):
        if g[b - 1] - g[a] >= HOLD_MIN_S and (abs(thr[a]) > ZERO or abs(trn[a]) > ZERO):
            holds.append((g[a], g[b - 1] + (g[1] - g[0]), float(np.mean(thr[a:b])), float(np.mean(trn[a:b]))))
    return holds


def cut(run, n, name, lo, hi, whole=None):
    """One stretch of the run as a segment: its commands, camera fixes and
    IMU samples, and what kind of drive it is. A test maneuver starts from
    rest. A stretch of free driving does not: it is a piece of a longer drive
    (`whole`, the segment it was cut from), which is replayed once from its
    start, and the piece of that replay is laid on the measured position."""
    free = whole is not None
    s = SimpleNamespace(n=n, name=name, lo=lo, hi=hi, warm=free, th0=0.0)
    g = np.arange(lo, hi, 0.01)
    thr, trn = command_at(run, g)
    active = (np.abs(thr) > ZERO) | (np.abs(trn) > ZERO)
    s.t_go = float(g[np.argmax(active)]) if active.any() and not free else float(lo)
    s.holds = find_holds(g, thr, trn)
    held = sum(np.sum((g >= a) & (g < b)) for a, b, _, _ in s.holds) / max(1, active.sum())
    only_thr = any(abs(trn_) < ZERO for _, _, _, trn_ in s.holds)
    only_trn = any(abs(thr_) < ZERO for _, _, thr_, _ in s.holds)
    both = any(abs(thr_) > ZERO and abs(trn_) > ZERO for _, _, thr_, trn_ in s.holds)
    s.kind = ("free" if free else "still" if not active.any() else "free" if held < 0.8 or (only_thr and only_trn)
              else "arc" if both else "throttle" if only_thr else "spin")

    # Commands to replay: from just before the robot is first asked to move (free driving: from WARM_S before it
    # begins, the driver's sticks included, so the simulated robot is already moving as the real one was)
    if free:
        s.tc, s.left, s.right, s.sg = whole.tc, whole.left, whole.right, whole.sg
    else:
        first = lo - WARM_S if s.kind == "free" else s.t_go - 0.15
        m = (run.tc >= first) & (run.tc <= hi) if len(run.tc) else np.zeros(0, bool)
        s.tc, s.left, s.right = run.tc[m], run.left[m], run.right[m]
        if m.any():
            hi_g = max(hi, float(s.tc[-1])) + 0.011
            s.sg = np.arange(s.tc[0], hi_g, 0.01)
            if len(s.sg) < 2:
                s.sg = np.array([float(s.tc[0]), float(s.tc[0]) + 0.02])
        else:
            s.sg = np.array([lo, max(hi, lo + 0.02)])

    m = (run.tp >= lo) & (run.tp <= hi)
    tp, pxy = run.tp[m], run.pxy[:, m]
    if len(tp) >= 7:                                               # drop fixes that jump away from their neighbours
        med = np.array([np.median(np.lib.stride_tricks.sliding_window_view(np.pad(c, 2, mode="edge"), 5), axis=1)
                        for c in pxy])
        near = np.hypot(*(pxy - med)) < 1.5
        if near.sum() >= 5:
            tp, pxy = tp[near], pxy[:, near]
    s.tp, s.pxy = tp, pxy
    if len(tp) < 5:
        return None
    if free:                                                       # where the camera had the robot as the stretch began
        m = tp <= lo + 0.3
        s.p0 = (np.array([np.polyval(np.polyfit(tp[m], c[m], 1), lo) for c in pxy]) if m.sum() >= 4 else pxy[:, :3].mean(axis=1))
    else:
        rest = tp <= s.t_go + 0.02
        s.p0 = np.median(pxy[:, rest] if rest.sum() >= 3 else pxy[:, :3], axis=1)
    s.travel = float(np.hypot(*(pxy - s.p0[:, None])).max())
    if run.has_imu:
        m = (run.ti >= lo) & (run.ti <= hi)
        s.ti, s.gyro, s.yaw = run.ti[m], run.gyro[m], run.yaw[m]
        s.raw_gyro, s.raw_yaw = run.raw_gyro[m], run.raw_yaw[m]
        s.acc = run.acc[:, m]
        s.acc_z = run.acc_z[m]
    return s


def find_segments(run):
    """The run cut into segments: one per maneuver in events.csv. Where there
    are none (a flight of the policy), or a maneuver is not a test drive, the
    driving is cut into stretches of FREE_S seconds, each replayed by itself."""
    ev = run.events
    starts = [(t, m, det) for t, e, m, det in ev if e == "maneuver_start"]
    taken = [t for t, e, _, _ in ev if e == "override_on"]         # the driver has the robot from here ...
    given = [t for t, e, _, _ in ev if e == "override_off"]        # ... to here
    last = run.tp[-1]
    windows = []
    for i, (t, name, det) in enumerate(starts):
        nxt = starts[i + 1][0] if i + 1 < len(starts) else float("inf")
        ends = [te for te, e, _, _ in ev if e in ("maneuver_end", "abort") and t < te <= nxt]
        end = ends[0] if ends else min(nxt, (run.tc[run.tc < nxt][-1] if (run.tc < nxt).any() else t))
        lo = max([t - PRE_S] + [x for x in given if x <= t][-1:] + [w[1] for w in windows[-1:]])
        hi = min([end + TAIL_S, nxt - 0.02, last] + [x for x in taken if x > t][:1])
        windows.append((lo, hi, name))
    if not starts:
        flown = run.meta.get("maneuvers") or [{}]
        name = str(flown[0].get("name", "drive"))
        if given:                                                  # each stretch the driver left the robot to itself
            windows = [(t, min([x for x in taken if x > t][:1] + [last]), name) for t in given]
        elif len(run.tc):                                          # no events at all: each burst of commands
            gaps = np.nonzero(np.diff(run.tc) > 1.0)[0]
            windows = [(run.tc[a] - PRE_S, min(run.tc[b] + TAIL_S, last), name)
                       for a, b in zip(np.r_[0, gaps + 1], np.r_[gaps, len(run.tc) - 1])]
        else:
            windows = [(run.tp[0], last, "whole run")]

    segs = []
    for lo, hi, name in windows:
        if hi - lo < 0.2:
            continue
        s = cut(run, len(segs), name, lo, hi)
        if s is not None and s.kind == "free":
            pieces = [cut(run, 0, f"{name} {a - lo:.0f}-{min(a + FREE_S, hi) - lo:.0f} s", a, min(a + FREE_S, hi), whole=s)
                      for a in np.arange(lo, hi - 0.5, FREE_S)]
        else:
            pieces = [s]
        for piece in pieces:
            if piece is not None:
                piece.n = len(segs)
                segs.append(piece)
    return segs


# ─── Noise and timing of the sensors ──────────────────────────────────────

def measure_noise(run, segs):
    """Scatter of the camera and the IMU while the robot stands still: the
    `still` maneuvers and the standing start of every other one."""
    out = dict(pos=float("nan"), n_pos=0, gyro=float("nan"), gyro_bias=0.0, yaw=float("nan"), yaw_drift=float("nan"),
               acc=float("nan"), accel_z_median=float("nan"))
    quiet = [(s.lo, s.hi if s.kind == "still" else s.t_go) for s in segs]
    quiet = [(a, b) for a, b in quiet if b - a >= 0.3]
    dev = []
    for a, b in quiet:
        m = (run.tp >= a) & (run.tp <= b)
        if m.sum() >= 5:
            dev.append(run.pxy[:, m] - np.median(run.pxy[:, m], axis=1, keepdims=True))
    if dev:
        dev = np.concatenate(dev, axis=1).ravel()
        out.update(pos=1.4826 * float(np.median(np.abs(dev))), n_pos=dev.size // 2)

    dt_f = np.diff(run.frame_t) if len(run.frame_t) >= 2 else np.array([1.0 / 30.0])
    dt_f = dt_f[dt_f > 1e-5]
    period = float(np.median(dt_f)) if len(dt_f) else 1.0 / 30.0
    spans = [(s.lo, s.hi) for s in segs] or [(float(run.tp[0]), float(run.tp[-1]))]
    want = sum(max(0.0, b - a) for a, b in spans) / max(period, 1e-4)
    got = sum(np.sum((run.tp >= a) & (run.tp <= b)) for a, b in spans)
    out.update(period=period, frames=max(want, 1.0), dropout=float(np.clip(1.0 - got / max(want, 1.0), 0.0, 1.0)))

    if run.has_imu:
        gy, yw, drift, ac, az_all = [], [], [], [], []
        for a, b in quiet:
            m = (run.ti >= a) & (run.ti <= b)
            if m.sum() >= 5 and np.ptp(run.ti[m]) > 0.15:
                gy.append(run.gyro[m])
                line = np.polyfit(run.ti[m], run.yaw[m], 1)
                yw.append(run.yaw[m] - np.polyval(line, run.ti[m]))
                drift.append(line[0])
                am = run.acc[:, m]
                if np.isfinite(am).any():
                    med = np.array([[np.nanmedian(row) if np.isfinite(row).any() else np.nan] for row in am])
                    ac.append(am - med)
                azm = run.acc_z[m]
                if np.isfinite(azm).any():
                    az_all.append(azm[np.isfinite(azm)])
        if gy:
            gy = np.concatenate(gy)
            out.update(gyro_bias=float(np.median(gy)), gyro=mad(gy), yaw=mad(np.concatenate(yw)),
                       yaw_drift=float(np.median(drift)))
            if ac:
                ac = np.concatenate(ac, axis=1).ravel()
                if np.isfinite(ac).any():
                    out["acc"] = mad(ac[np.isfinite(ac)])
        if az_all:
            out["accel_z_median"] = float(np.median(np.concatenate(az_all)))
        elif len(run.acc_z) and np.isfinite(run.acc_z).any():
            out["accel_z_median"] = float(np.nanmedian(run.acc_z))
    return out


# ─── Direct estimators: read off the data, no model ───────────────────────

def first_order(run, s, sigma):
    """One throttle-only drive as a delayed first-order lag, nothing else:
    distance along the drive = the throttle command, late by `delay`, smoothed
    with time constant `tau`, times `speed` (ft/s per unit of throttle), added
    up. Returns (speed, tau, delay)."""
    from scipy.signal import lfilter
    sigma = max(float(sigma) if np.isfinite(sigma) else 0.2, 0.02)
    u = command_at(run, s.sg)[0]
    d = s.pxy - s.p0[:, None]
    far = d[:, np.hypot(*d) > 0.5 * s.travel]
    if far.shape[1] < 2:
        far = d
    line = np.linalg.svd(far @ far.T)[0][:, 0]                     # the line it drove along
    dist = line @ d

    def travelled(speed, tau, delay):
        a = math.exp(-0.01 / max(tau, 1e-4))
        return np.interp(s.tp - delay, s.sg, np.cumsum(lfilter([1 - a], [1, -a], u)) * 0.01 * speed)
    if np.dot(dist, travelled(10.0, 0.15, 0.15)) < 0:
        dist = -dist
    sol = least_squares(lambda p: travelled(*p) - dist, [10.0, 0.15, 0.15], bounds=([0.5, 0.01, 0.0], [45.0, 1.5, 0.8]),
                        loss="soft_l1", f_scale=3 * sigma, x_scale=[5.0, 0.1, 0.1])
    return sol.x


def direct_throttle(run, L, sigma):
    """Each throttle-only drive read by itself as a delayed first-order lag
    (first_order), then top speed, dead zone and reverse from the line through
    the steady speeds of the throttle levels."""
    fwd, rev, tau, delay = {}, {}, [], []
    for s in L:
        if len(s.holds) != 1:                                      # a doublet has two gears in it; the fit takes care of it
            continue
        try:
            speed, t, d = first_order(run, s, sigma)
        except Exception:
            continue
        level = s.holds[0][2]
        if abs(level) < ZERO:
            continue
        (fwd if level > 0 else rev).setdefault(round(abs(level), 2), []).append(speed * abs(level))
        tau.append(t)
        delay.append(d)

    def line(levels):
        """Speed at full command and the command that just gives none."""
        lv = sorted(levels)
        v = [float(np.median(levels[x])) for x in lv]
        if len(lv) >= 2:
            a, b = np.polyfit(lv, v, 1)
            if abs(a) > 1e-4:
                return max(0.5, a + b), float(np.clip(-b / a, 0.0, 0.4))
        return max(0.5, v[0] / max(lv[0], 0.05)), None
    out = dict(n_fwd=len(fwd), n_rev=len(rev), top_level=max(list(fwd) + list(rev) + [0.0]), speeds={"fwd": fwd, "rev": rev},
               tau=float(np.median(tau)) if tau else None, delay=float(np.median(delay)) if delay else None)
    if fwd:
        top, db = line(fwd)
        out.update(v_max=top / V_MAX_FT, deadband=db)
        if rev and top > 1e-4:
            top_rev, _ = line(rev)
            out["reverse"] = (top_rev / top) * (1 - (db or 0.0)) + (db or 0.0)
    return out


def direct_spin(S, bias):
    """Steady yaw rate of each turn hold (median gyro over its second half),
    the slope of the gyro on the way up, and when the way up began. Also records
    steady turn rates per level (CCW and CW) and checks gyro vs d(yaw)/dt."""
    ratio, rate, slope, onset = {}, [], [], []
    rates_ccw, rates_cw = {}, {}
    quat_agree = []
    for s in S:
        for t_on, t_off, _, trn in s.holds:
            if abs(trn) < ZERO:
                continue
            hold_len = t_off - t_on
            w = (s.ti > t_on + 0.5 * hold_len + 0.05) & (s.ti < t_off)
            if w.sum() < 3:
                w = (s.ti > t_on + 0.4 * hold_len) & (s.ti <= t_off + 0.03)
            if w.sum() < 3:
                continue
            om = float(np.median(s.gyro[w])) - bias
            if abs(om) < 1e-4:
                continue
            ratio.setdefault(round(trn, 2), []).append(om / (trn * YAW_RATE_MAX))
            rate.append(abs(om))
            bucket = rates_ccw if trn > 0 else rates_cw
            bucket.setdefault(round(abs(trn), 2), []).append(om)
            if np.ptp(s.ti[w]) > 0.15:
                dyaw_dt = float(np.polyfit(s.ti[w], s.yaw[w], 1)[0])
                if abs(dyaw_dt) > 0.1:
                    quat_agree.append(bool(np.sign(dyaw_dt) == np.sign(om)))
            up = (s.gyro - bias) * np.sign(om)
            i = np.nonzero((s.ti > t_on) & (up > 0.7 * abs(om)))[0]
            j = np.nonzero((s.ti > t_on) & (up < 0.2 * abs(om)) & (s.ti < (s.ti[i[0]] if len(i) else t_off)))[0]
            if len(i) and len(j) and i[0] - j[-1] >= 2:
                a, b = np.polyfit(s.ti[j[-1]:i[0] + 1], up[j[-1]:i[0] + 1], 1)
                if a > 0.2:
                    slope.append(a)
                    onset.append(-b / a - t_on)
    if not ratio:
        return None
    by_level = {}
    for lvl, r in ratio.items():
        by_level.setdefault(abs(lvl), []).append(float(np.median(r)))
    gain = max((float(np.mean(r)) for r in by_level.values()), key=abs)
    left = [float(np.median(r)) for lvl, r in ratio.items() if lvl > 0]
    right = [float(np.median(r)) for lvl, r in ratio.items() if lvl < 0]
    lr = None
    if left and right and abs(max(right, key=abs)) > 1e-4:
        lr = float(max(left, key=abs) / max(right, key=abs) - 1.0)
    return dict(yaw_gain=gain, top=max(rate) / YAW_RATE_MAX,
                alpha=float(np.median(slope)) / ALPHA_MAX_RPS2 if slope else None,
                d_imu=float(np.clip(np.median(onset), 0.0, 0.5)) if onset else None,
                left_right=lr,
                quat_consistent=(all(quat_agree) if quat_agree else None),
                rates_ccw={str(k): float(np.median(v)) for k, v in sorted(rates_ccw.items())},
                rates_cw={str(k): float(np.median(v)) for k, v in sorted(rates_cw.items())},
                ratios={str(k): float(np.median(v)) for k, v in sorted(ratio.items())})


def direct_arc(A, num, sigma):
    """Each steady arc as a circle: turn rate is how fast the robot goes round
    its centre, speed is radius x turn rate. From those, the turn rate per unit
    of turn command and the share of speed the turn costs. Only arcs long
    enough to show a clean piece of circle are read this way.

    Also which way every arc bends, from how the line from its start to the
    robot swings round: `mirrored` is True when most bend against their turn
    command."""
    gain, bleed, bends = [], [], []
    for s in A:
        for t_on, t_off, thr, trn in s.holds:
            if abs(thr) < ZERO or abs(trn) < ZERO:
                continue
            d = s.pxy - s.p0[:, None]
            far = (np.hypot(*d) > max(1.0, 5 * sigma)) & (s.tp < t_off + num["d_cam"] + 0.3)
            if far.sum() >= 6:
                bearing = np.unwrap(np.arctan2(d[1, far], d[0, far]))
                swing = np.median(bearing[-3:]) - np.median(bearing[:3])
                if abs(swing) > 0.15:
                    bends.append(np.sign(swing) == np.sign(trn))
            w = (s.tp > t_on + num["d_cam"] + 0.4 * (t_off - t_on)) & (s.tp < t_off + 0.3 * num["d_cam"])
            if w.sum() < 12 or np.ptp(s.tp[w]) < 0.6:
                continue
            x, y = s.pxy[:, w]
            a, b, c = np.linalg.lstsq(np.c_[x, y, np.ones_like(x)], -(x * x + y * y), rcond=None)[0]
            cx, cy = -a / 2, -b / 2
            radius = math.sqrt(max(cx * cx + cy * cy - c, 1e-9))
            off_circle = np.hypot(x - cx, y - cy) - radius
            phi = np.unwrap(np.arctan2(y - cy, x - cx))
            if np.ptp(phi) < 0.5 or radius < 0.5 or np.sqrt(np.mean(off_circle ** 2)) > 3 * sigma:
                continue                                           # not a clean piece of a circle
            omega = np.polyfit(s.tp[w], phi, 1)[0]
            eff = thr * (num["reverse"] if thr < 0 else 1.0)
            eff = np.sign(eff) * max(abs(eff) - num["deadband"], 0.0) / (1 - num["deadband"])
            cap = YAW_RATE_MAX * num["yaw"]
            gain.append((omega - num["pull"] * eff * cap) / (trn * YAW_RATE_MAX))
            straight = abs(eff) * num["v_max"] * V_MAX_FT
            if straight > 0.5:
                bleed.append((1 - radius * abs(omega) / straight) * cap / abs(omega))
    return dict(yaw_gain=float(np.median(gain)) if gain else None, bleed=float(np.median(bleed)) if bleed else None,
                mirrored=len(bends) > 0 and sum(bends) < len(bends) / 2)


# ─── Fitting the simulator's drive model ──────────────────────────────────

def replay_cols(seg, num, names=(), X=None):
    """Replay a segment's commands from rest at the origin, once per row of X
    (the numbers `names` take that row's values; the rest come from `num`).
    Returns the simulator's output on seg.sg, one column per row, and each
    column's delays."""
    k = 1 if X is None else len(X)
    cols = {key: np.full(k, float(num[key])) for key in list(NOMINAL) + ["d_cam", "d_imu"]}
    for i, name in enumerate(names):
        cols[name] = X[:, i]
    out = plant.simulate(seg.tc, seg.left, seg.right, (0.0, 0.0, 0.0), t_out=seg.sg, **{key: cols[key] for key in NOMINAL})
    if k == 1:
        out = {key: (v if key == "t" else v[:, None]) for key, v in out.items()}
    return out, cols


def path_error(seg, sx, sy, delay, until=None):
    """Measured minus replayed position at each camera fix, (2, N), with the
    replay turned about the start point by the angle that fits best. That
    angle is the heading the robot started the maneuver with (for a stretch
    of free driving: the turn from the replay's frame to the floor's)."""
    m = slice(None) if until is None else seg.tp <= until
    at = lambda t: np.array([np.interp(t - delay, seg.sg, sx), np.interp(t - delay, seg.sg, sy)])
    a = at(seg.tp[m]) - (at(seg.lo)[:, None] if seg.warm else 0.0)
    b = (seg.pxy - seg.p0[:, None])[:, m]
    th = math.atan2(np.sum(a[0] * b[1] - a[1] * b[0]), np.sum(a[0] * b[0] + a[1] * b[1]))
    c, s = math.cos(th), math.sin(th)
    return b - np.array([c * a[0] - s * a[1], s * a[0] + c * a[1]]), th


def solve(names, x0, residual_cols):
    """Least squares over the numbers `names`. residual_cols(X) returns one
    column of residuals (in units of the noise) per row of X. Large residuals
    count less (soft-L1), so a few bad camera fixes do not steer the answer.

    Returns the numbers, their covariance, the rms residual, and the pieces
    the covariance was made from (residuals, slopes, weights). The covariance
    is widened when the residuals are larger than the noise or hang together
    in time (the model does not have the shape of the data). A number the
    data does not react to at all gets an infinite variance."""
    lo, hi, h = (np.array([LIMITS[n][i] for n in names]) for i in range(3))
    x0 = np.asarray(x0, dtype=float)
    x0 = np.where(np.isfinite(x0), x0, 0.5 * (lo + hi))
    x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)
    memo = {}

    def both(x):
        """Residuals and their slopes at x, from one batched replay."""
        key = x.tobytes()
        if key not in memo:
            memo.clear()
            step = np.where(x + h < hi, h, -h)
            R = residual_cols(np.vstack([x, x + np.diag(step)]))
            memo[key] = (R[:, 0], (R[:, 1:] - R[:, :1]) / step)
        return memo[key]

    sol = least_squares(lambda x: both(x)[0], x0, jac=lambda x: both(x)[1], bounds=(lo, hi), x_scale=10 * h,
                        loss="soft_l1", f_scale=3.0, max_nfev=40, xtol=1e-6, ftol=1e-8)
    r, J = both(sol.x)
    if len(r) == 0:
        return sol.x, np.full((len(names), len(names)), np.inf), float("nan"), (r, J, np.array([]), np.zeros(len(names), bool), 1.0)
    w = 1.0 / np.sqrt(1.0 + (r / 3.0) ** 2)
    rho = 0.0
    if len(r) >= 3 and np.std(r[:-1]) > 1e-12 and np.std(r[1:]) > 1e-12:
        c = float(np.corrcoef(r[:-1], r[1:])[0, 1])
        if np.isfinite(c):
            rho = float(np.clip(c, 0.0, 0.95))
    widen = max(1.0, 1.4826 * float(np.median(np.abs(r)))) * math.sqrt((1 + rho) / (1 - rho))
    if not np.isfinite(widen) or widen < 1.0:
        widen = 1.0
    A = (J * w[:, None]).T @ J
    live = np.diag(A) * h * h > 1e-3                               # one step of this number changes something
    cov = np.full((len(names), len(names)), np.inf)
    if live.any():
        cov[np.ix_(live, live)] = widen ** 2 * np.linalg.pinv(A[np.ix_(live, live)])
    return sol.x, cov, float(np.sqrt(np.mean(r * r))), (r, J, w, live, widen)


def fit_group(segs, num, names, signal, sigma, bias=0.0):
    """Fit the numbers `names` to the camera path ("path") or the gyro
    ("gyro") of a group of segments, and update `num`.

    The uncertainty of each number is the larger of two: the one the least
    squares gives (solve), and how much the answer moves when each maneuver in
    turn is left out (a jackknife, taken as one least-squares step from the
    answer so it costs no more replays). The second is the honest one when
    the maneuvers disagree with each other more than the noise explains.

    Returns sigma by name, the rms residual in units of the noise, and two
    functions: the sigma of a sum of two of the numbers, and the range of
    values of one number the data allows (see `allowed`)."""
    rows = []                                                      # residuals per segment, to take one out again

    def residual_cols(X):
        parts = []
        for s in segs:
            out, cols = replay_cols(s, num, names, X)
            if signal == "path":
                parts.append(np.stack([path_error(s, out["x_ft"][:, j], out["y_ft"][:, j], cols["d_cam"][j])[0].ravel()
                                       for j in range(len(X))], axis=1) / sigma)
            else:
                parts.append(np.stack([s.gyro - bias - np.interp(s.ti - cols["d_imu"][j], s.sg, out["omega_rps"][:, j])
                                       for j in range(len(X))], axis=1) / sigma)
        rows[:] = [len(p) for p in parts]
        return np.vstack(parts)
    x, cov, rms, (r, J, w, live, widen) = solve(names, [num[n] for n in names], residual_cols)
    num.update(zip(names, map(float, x)))

    n, ends = len(segs), np.cumsum([0] + rows)
    left_out = np.tile(x, (n, 1))
    if n > 1 and live.any():
        Jl = J[:, live]
        A, g = (Jl * w[:, None]).T @ Jl, Jl.T @ (w * r)
        for i in range(n):
            m = slice(ends[i], ends[i + 1])
            Ai, gi = (Jl[m] * w[m, None]).T @ Jl[m], Jl[m].T @ (w[m] * r[m])
            dA = A - Ai
            if np.all(np.isfinite(dA)):
                try:
                    left_out[i, live] = x[live] - np.linalg.pinv(dA) @ (g - gi)
                except np.linalg.LinAlgError:
                    pass
    spread = lambda v: math.sqrt((n - 1) / n * float(np.sum((v - v.mean()) ** 2)))
    sig = {name: float(max(math.sqrt(cov[i, i]), spread(left_out[:, i]))) for i, name in enumerate(names)}

    def sigma_of_sum(a, b):
        i, j = names.index(a), names.index(b)
        var = cov[i, i] + cov[j, j] + 2 * cov[i, j]
        return float(max(math.sqrt(max(var, 0.0)) if np.isfinite(var) else float("inf"), spread(left_out[:, i] + left_out[:, j])))

    def allowed(name, grid):
        """The lowest and highest value in `grid` that `name` can be held at
        without the fit getting clearly worse (2 sigma), the other numbers
        re-adjusting to first order, and the value that fits best. For a
        number that acts through a limit, which the data may only bound from
        one side."""
        i = names.index(name)
        X = np.tile(x, (len(grid), 1))
        X[:, i] = grid
        R = residual_cols(X)
        others = live & (np.arange(len(names)) != i)
        Jo, cost = J[:, others], []
        for c in range(len(grid)):
            wc = 1.0 / np.sqrt(1.0 + (R[:, c] / 3.0) ** 2)
            g = Jo.T @ (wc * R[:, c])
            cost.append(18.0 * np.sum(np.sqrt(1.0 + (R[:, c] / 3.0) ** 2) - 1.0) - g @ np.linalg.pinv((Jo * wc[:, None]).T @ Jo) @ g)
        cost_arr = np.asarray(cost, dtype=float)
        ok = (cost_arr - np.nanmin(cost_arr)) / max(widen ** 2, 1e-9) < 4.0
        if not ok.any():
            ok[int(np.nanargmin(cost_arr))] = True
        return float(grid[ok].min()), float(grid[ok].max()), float(grid[int(np.nanargmin(cost_arr))])
    return sig, rms, sigma_of_sum, allowed


def entry(value, sigma=None, quality="measured", how="", note="", direct=None, unit="", real=None, real_sigma=None):
    """One number of fit.json. `value` is in the simulator's terms, `real`
    in real units; quality is measured / weak / bound / not measured."""
    f = lambda v: None if v is None or not np.isfinite(v) else float(v)
    return dict(value=f(value), sigma=f(sigma), quality=quality, real=f(real if real is not None else value),
                real_sigma=f(real_sigma if real_sigma is not None else sigma), unit=unit, direct=f(direct),
                how=how, note=note)


def judged(name, value, sigma, **kw):
    """An entry for a fitted simulator number, with its quality judged from
    its uncertainty against the width of the range the simulator trains over."""
    scale, unit = REAL.get(name, (1.0, kw.pop("unit", "")))
    lo, hi = TRAINS_OVER.get(name, (0.0, abs(value) or 1.0))
    quality = ("not measured" if not np.isfinite(sigma) else "weak" if sigma > 0.15 * (hi - lo) else "measured")
    if quality == "not measured":
        kw["note"] = (kw.get("note", "") + " The data does not react to this number.").strip()
    return entry(value, sigma, kw.pop("quality", quality), unit=unit, real=kw.pop("real", value * scale),
                 real_sigma=sigma * scale if np.isfinite(sigma) else None, **kw)


def check_alignment(run, segs, S, A, noise, sig_p, warnings):
    """Automatic gyro_sign and y_down / frame handedness checks using raw sensor streams.
    Disambiguates:
      - gyro_sign: -1.0 (IMU Z inverted / upside down)
      - y_down: true    (camera Y inverted / left-handed arena frame)
      - swapped treads  (both IMU & camera turn opposite to commanded turn while IMU is upright)
    Also flips gyro/yaw or camera Y internally when inverted so downstream physics fits still succeed."""
    az_med = noise.get("accel_z_median", float("nan"))
    az_upside_down = bool(np.isfinite(az_med) and az_med < -5.0)
    az_in_g_units = bool(np.isfinite(az_med) and 0.65 < abs(az_med) < 1.35)
    if az_in_g_units:
        warnings.append(f"IMU accel_z reads {az_med:+.2f} while still (looks like units of g instead of m/s^2). "
                        "Check telemetry_receiver_ros.py accelerometer scaling.")

    gyro_votes = []
    quat_votes = []
    raw_bias = noise["gyro_bias"] if np.isfinite(noise["gyro_bias"]) else 0.0
    if run.has_imu:
        for s in S + A:
            if not hasattr(s, "ti") or len(s.ti) < 6:
                continue
            for t_on, t_off, _, trn in s.holds:
                if abs(trn) < 0.1:
                    continue
                hold_len = t_off - t_on
                w = (s.ti > t_on + 0.45 * hold_len) & (s.ti <= t_off + 0.03)
                if w.sum() < 3:
                    continue
                om = float(np.median(s.raw_gyro[w])) - raw_bias
                if abs(om) > 0.15:
                    gyro_votes.append(bool(np.sign(om) == np.sign(trn)))
                if np.ptp(s.ti[w]) > 0.15:
                    dyaw = float(np.polyfit(s.ti[w], s.raw_yaw[w], 1)[0])
                    if abs(dyaw) > 0.15 and abs(om) > 0.15:
                        quat_votes.append(bool(np.sign(dyaw) == np.sign(om)))

    cam_cmd_votes = []
    cam_imu_votes = []
    for s in A:
        for t_on, t_off, thr, trn in s.holds:
            if abs(thr) < ZERO or abs(trn) < ZERO:
                continue
            d = s.pxy - s.p0[:, None]
            far = (np.hypot(*d) > max(1.0, 5 * sig_p)) & (s.tp < t_off + 0.45)
            if far.sum() < 6:
                continue
            bearing = np.unwrap(np.arctan2(d[1, far], d[0, far]))
            swing = float(np.median(bearing[-3:]) - np.median(bearing[:3]))
            if abs(swing) <= 0.15:
                continue
            cam_cmd_votes.append(bool(np.sign(swing) == np.sign(trn)))
            if run.has_imu and hasattr(s, "ti") and len(s.ti) >= 6:
                t_a, t_b = float(s.tp[far][0]), float(s.tp[far][-1])
                dy_imu = float(np.interp(t_b, s.ti, s.raw_yaw) - np.interp(t_a, s.ti, s.raw_yaw))
                if abs(dy_imu) > 0.15:
                    cam_imu_votes.append(bool(np.sign(swing) == np.sign(dy_imu)))

    gyro_ok = None if not gyro_votes else (sum(gyro_votes) >= len(gyro_votes) / 2)
    quat_ok = None if not quat_votes else (sum(quat_votes) >= len(quat_votes) / 2)
    cam_ok = None if not cam_cmd_votes else (sum(cam_cmd_votes) >= len(cam_cmd_votes) / 2)
    cam_imu_ok = None if not cam_imu_votes else (sum(cam_imu_votes) >= len(cam_imu_votes) / 2)

    rec_gyro_sign = 1.0
    rec_y_down = False
    internal_flip_gyro = False
    internal_flip_cam = False
    treads_swapped = False
    gyro_status = "NOT_TESTED"
    y_down_status = "NOT_TESTED"
    diagnosis = "No turning maneuvers available to verify sign/frame alignment."

    if gyro_ok is not None:
        gyro_status = "PASS" if gyro_ok else "FLIPPED"
    if cam_ok is not None:
        y_down_status = "PASS" if cam_ok else "FLIPPED"

    if gyro_ok is False and cam_ok is False:
        if az_upside_down:
            rec_gyro_sign = -1.0
            rec_y_down = True
            internal_flip_gyro = True
            internal_flip_cam = True
            diagnosis = ("Both IMU gyro and camera arcs are inverted AND accel_z < -5 m/s^2: "
                         "set gyro_sign: -1.0 AND y_down: true in saw_policy.yaml.")
            warnings.append("IMU is inverted (set gyro_sign: -1.0) AND camera Y-axis is inverted (set y_down: true)!")
        else:
            # Turn itself is physically reversed (swapped treads / reversed steering channel).
            # NEVER recommend flipping gyro_sign or y_down in saw_policy.yaml — fix tread_calibration.json
            # or swap the treads instead! Flip internally ONLY so downstream physics fits still converge.
            treads_swapped = True
            gyro_status = "SWAPPED_TREADS"
            y_down_status = "SWAPPED_TREADS"
            rec_gyro_sign = 1.0
            rec_y_down = False
            internal_flip_gyro = True
            internal_flip_cam = True
            diagnosis = ("BOTH IMU gyro and camera arcs turned OPPOSITE to the turn command while IMU appears upright: "
                         "SWAPPED TREADS / REVERSED TURN! Fix nemesis_control/tread_calibration.json or swap L/R treads; "
                         "do NOT flip gyro_sign or y_down in saw_policy.yaml!")
            warnings.append("CRITICAL: Both IMU and camera saw the robot turn OPPOSITE to the turn command — "
                            "fix tread_calibration.json / swap left-right treads or reverse steering channel; "
                            "do NOT flip gyro_sign or y_down in saw_policy.yaml!")
    elif gyro_ok is False:
        rec_gyro_sign = -1.0
        internal_flip_gyro = True
        diagnosis = ("IMU gyro reads NEGATIVE for a CCW (+left) turn command — set gyro_sign: -1.0 in "
                     "saw_policy.yaml and SIM2REAL/settings.yaml.")
        warnings.append("IMU gyro reads NEGATIVE for CCW (+left) turn commands! Set gyro_sign: -1.0 in "
                        "nemesis_policy_engine/config/saw_policy.yaml and SIM2REAL/settings.yaml "
                        "(IMU was flipped internally for this analysis).")
    elif cam_ok is False:
        rec_y_down = True
        internal_flip_cam = True
        diagnosis = ("Camera arcs curve OPPOSITE to the turn command (while IMU agrees with command): "
                     "camera arena Y-axis is inverted — set y_down: true in saw_policy.yaml!")
        warnings.append("Camera arena frame is mirrored (arcs curve opposite to turn command while IMU agrees)! "
                        "Set y_down: true in nemesis_policy_engine/config/saw_policy.yaml "
                        "(camera Y was flipped internally for this analysis).")
    elif gyro_ok is True and cam_ok is True:
        diagnosis = "PASS — IMU gyro_sign (+1.0) and camera frame handedness (y_down: false) match commands."
    elif gyro_ok is True:
        diagnosis = ("IMU gyro_sign (+1.0) PASS on spins. Camera y_down not tested (add arc_left/arc_right "
                     "to verify camera frame handedness).")
    elif cam_ok is True:
        diagnosis = "Camera frame handedness (y_down: false) PASS on arcs. IMU gyro_sign not tested (no IMU/spins)."

    if quat_ok is False:
        warnings.append("IMU quaternion yaw rate d(yaw)/dt has OPPOSITE sign to gyro_z! Check IMU firmware/frame.")
    if az_upside_down and gyro_ok is None:
        warnings.append(f"IMU accel_z is {az_med:+.2f} m/s^2 while still (upside-down mounting suspected; run spins to verify gyro_sign).")

    # Flip internally so physics model fitting still recovers accurate turn/bleed/pull numbers!
    if internal_flip_gyro and run.has_imu:
        noise["gyro_bias"] = -noise["gyro_bias"]
        for obj in [run] + [s for s in segs if hasattr(s, "ti")]:
            obj.gyro, obj.yaw = -obj.gyro, -obj.yaw
    if internal_flip_cam:
        run.pxy = np.array([run.pxy[0], -run.pxy[1]])
        for s in segs:
            s.pxy = np.array([s.pxy[0], -s.pxy[1]])
            s.p0 = np.array([s.p0[0], -s.p0[1]])

    return dict(
        gyro_sign_recommended=rec_gyro_sign,
        gyro_sign_status=gyro_status,
        gyro_votes=f"{sum(gyro_votes)}/{len(gyro_votes)}" if gyro_votes else "0/0",
        gyro_quat_consistent=quat_ok,
        y_down_recommended=rec_y_down,
        y_down_status=y_down_status,
        cam_arc_votes=f"{sum(cam_cmd_votes)}/{len(cam_cmd_votes)}" if cam_cmd_votes else "0/0",
        cam_vs_imu_votes=f"{sum(cam_imu_votes)}/{len(cam_imu_votes)}" if cam_imu_votes else "0/0",
        treads_swapped_suspect=treads_swapped,
        accel_z_median_mps2=float(az_med) if np.isfinite(az_med) else None,
        diagnosis=diagnosis,
    )


def _savgol_safe(y, win_pts, polyorder, deriv, delta):
    """Apply Savitzky-Golay derivative safely even on short arrays."""
    from scipy.signal import savgol_filter
    n = len(y)
    if n < 5:
        g = np.gradient(y, delta)
        return np.gradient(g, delta) if deriv == 2 else g
    w = min(n if n % 2 == 1 else n - 1, max(5, int(win_pts) | 1))
    p = min(polyorder, w - 1)
    return savgol_filter(y, window_length=w, polyorder=p, deriv=deriv, delta=delta)


def measure_linear_dynamics(run, L, num, noise):
    """Linear acceleration (a_max), 0->90% rise time, braking deceleration, and IMU linear accel cross-check."""
    # 1. Exact full-throttle step response from fitted Plant
    p_sim = plant.Plant(**{k: num[k] for k in NOMINAL})
    p_sim.reset(0.0, 0.0, 0.0)
    dt_p = 0.01
    v_step, a_step = [0.0], [0.0]
    for _ in range(300):                                           # 3.0 s full throttle forward
        st = p_sim.step(1.0, 1.0, dt=dt_p)
        a_step.append((st["v_fts"] - v_step[-1]) / dt_p)
        v_step.append(st["v_fts"])
    v_peak_model = float(max(v_step))
    a_max_model = float(max(a_step))
    t_rise_90_model = None
    t_rise_63_model = None
    if v_peak_model > 0.5:
        idx90 = next((i for i, v in enumerate(v_step) if v >= 0.90 * v_peak_model), None)
        idx63 = next((i for i, v in enumerate(v_step) if v >= 0.632 * v_peak_model), None)
        t_rise_90_model = idx90 * dt_p if idx90 is not None else None
        t_rise_63_model = idx63 * dt_p if idx63 is not None else None
    a_brake_vals = []
    v_prev = v_step[-1]
    for _ in range(200):                                           # 2.0 s neutral roll-out / brake
        st = p_sim.step(0.0, 0.0, dt=dt_p)
        a_brake_vals.append(-(st["v_fts"] - v_prev) / dt_p)
        v_prev = st["v_fts"]
    a_brake_model = float(max(a_brake_vals)) if a_brake_vals else None

    # 2. Empirical per-step camera velocity/acceleration + IMU linear accel cross-check
    cam_a_peaks, cam_rise90, cam_brakes = [], [], []
    imu_a_norm_peaks, imu_brakes, imu_onsets, imu_cam_ratios = [], [], [], []
    imu_x_signed_peaks = []
    best_step = None  # highest-throttle step for apples-to-apples camera vs IMU summary
    per_step = []
    d_cam = float(num.get("d_cam", NOMINAL_DELAY))
    tau_est = float(num.get("tau", NOMINAL["tau"]))
    sig_p = noise["pos"] if np.isfinite(noise["pos"]) and noise["n_pos"] >= 10 else 0.2
    az_med = noise.get("accel_z_median", float("nan"))
    imu_scale_ft = G_FT if (np.isfinite(az_med) and 0.65 < abs(az_med) < 1.35) else M_TO_FT

    for s in L:
        if len(s.holds) != 1:
            continue
        t_on, t_off, thr, _ = s.holds[0]
        hold_s = t_off - t_on
        if abs(thr) < 0.15 or len(s.tp) < 8:
            continue
        d = s.pxy - s.p0[:, None]
        far = d[:, np.hypot(*d) > 0.4 * s.travel]
        if far.shape[1] < 2:
            far = d
        line = np.linalg.svd(far @ far.T)[0][:, 0]
        dist = line @ d
        # Orient dist so positive = direction the robot actually moved during this step
        if float(np.median(dist[-3:]) - np.median(dist[:3])) < 0:
            dist = -dist

        # Noise-immune per-step first-order fit (avoids 2nd-derivative noise blowup on camera fixes)
        a_pk_cam = float("nan")
        v_ss_fit = float("nan")
        t90_fit = None
        try:
            sp_u, tau_s, _ = first_order(run, s, sig_p)
            v_ss_fit = float(sp_u * abs(thr))
            a_pk_cam = min(v_ss_fit / max(float(tau_s), 0.02), float(num["grip"]) * A_LONG_MAX_FT)
            t90_fit = float(tau_s) * math.log(10.0)
        except Exception:
            pass

        dt_g = 0.02
        tg = np.arange(float(s.tp[0]), float(s.tp[-1]) + 1e-6, dt_g)
        if len(tg) < 10:
            continue
        dg = np.interp(tg, s.tp, dist)
        win_v = max(7, int(round(min(0.30, max(0.18, 0.7 * tau_est)) / dt_g)) | 1)
        vg = _savgol_safe(dg, win_v, 2, 1, dt_g)

        t0_cam = t_on + d_cam
        t1_cam = t_off + d_cam
        w_ss = (tg >= t0_cam + 0.65 * hold_s) & (tg <= t1_cam + 0.04)
        v_ss = float(np.median(vg[w_ss])) if w_ss.sum() >= 3 else float(np.max(vg))
        if not np.isfinite(a_pk_cam):
            # Fallback: linear velocity slope over initial rise window
            w_acc = (tg >= t0_cam) & (tg <= t0_cam + min(0.30, max(0.14, 0.6 * tau_est)))
            if w_acc.sum() >= 4:
                a_pk_cam = float(np.polyfit(tg[w_acc], vg[w_acc], 1)[0])
        if np.isfinite(a_pk_cam) and a_pk_cam > 0.5:
            cam_a_peaks.append((abs(thr), a_pk_cam))
        t90_cam = None
        if v_ss > 1.5 and hold_s >= max(0.8, 2.5 * tau_est):
            # Only read empirical 0->90% directly when the hold is long enough to reach steady state
            w_rise = (tg >= t0_cam) & (tg <= t1_cam + 0.1)
            if w_rise.sum() >= 4:
                hits = np.nonzero(w_rise & (vg >= 0.90 * v_ss))[0]
                if len(hits):
                    t90_val = float(tg[hits[0]] - t0_cam)
                    if 0.02 <= t90_val <= hold_s + 0.1:
                        t90_cam = t90_val
                        cam_rise90.append(t90_val)
        elif t90_fit is not None and 0.03 <= t90_fit <= 4.0:
            t90_cam = t90_fit
            cam_rise90.append(t90_fit)

        # Braking deceleration: fit velocity decay slope right after throttle drops to zero
        a_brk_cam = float("nan")
        w_brk_lin = (tg >= t1_cam) & (tg <= min(float(tg[-1]), t1_cam + min(0.35, max(0.16, 0.7 * tau_est))))
        if w_brk_lin.sum() >= 4:
            slope_b = float(-np.polyfit(tg[w_brk_lin], vg[w_brk_lin], 1)[0])
            if slope_b > 0.5:
                a_brk_cam = slope_b
                cam_brakes.append((abs(thr), a_brk_cam))

        # IMU linear acceleration cross-check
        a_pk_imu_norm, a_brk_imu = None, None
        if run.has_imu and hasattr(s, "ti") and len(s.ti) >= 8 and hasattr(s, "acc"):
            ax, ay = s.acc[0], s.acc[1]
            ax_fin = np.isfinite(ax)
            if ax_fin.sum() >= 6:
                q_mask = (s.ti < t_on) & ax_fin
                ax0 = float(np.median(ax[q_mask])) if q_mask.sum() >= 3 else float(np.median(ax[ax_fin][:3]))
                ay_fin = np.isfinite(ay)
                ay0 = float(np.median(ay[(s.ti < t_on) & ay_fin])) if ((s.ti < t_on) & ay_fin).sum() >= 3 else (
                    float(np.median(ay[ay_fin][:3])) if ay_fin.any() else 0.0)
                dax = (ax - ax0) * imu_scale_ft * (1.0 if thr > 0 else -1.0)
                day = ((ay - ay0) * imu_scale_ft) if ay_fin.any() else np.zeros_like(dax)
                dax = np.where(np.isfinite(dax), dax, 0.0)
                day = np.where(np.isfinite(day), day, 0.0)
                norm_a = np.hypot(dax, day)
                wi_acc = (s.ti >= t_on) & (s.ti <= t_on + min(hold_s, max(0.45, 1.5 * tau_est)))
                if wi_acc.sum() >= 3:
                    # Mean of top-2 samples rejects single-sample vibration glitches without clipping 22 Hz peaks
                    top2 = np.sort(norm_a[wi_acc])[-2:]
                    a_pk_imu_norm = float(np.mean(top2))
                    idx_m = int(np.argmax(np.abs(dax[wi_acc])))
                    imu_x_signed_peaks.append(float(dax[wi_acc][idx_m]))
                    if a_pk_imu_norm > 1.0:
                        imu_a_norm_peaks.append((abs(thr), a_pk_imu_norm))
                        if np.isfinite(a_pk_cam) and a_pk_cam > 1.0:
                            imu_cam_ratios.append(a_pk_imu_norm / a_pk_cam)
                        thresh = 0.30 * a_pk_imu_norm
                        hits_i = np.nonzero((s.ti >= t_on) & (s.ti <= t_on + 0.5) & (norm_a >= thresh))[0]
                        if len(hits_i):
                            lag_i = float(s.ti[hits_i[0]] - t_on)
                            if 0.0 <= lag_i <= 0.45:
                                imu_onsets.append(lag_i)
                wi_brk = (s.ti >= t_off) & (s.ti <= min(float(s.ti[-1]), t_off + max(0.5, 1.5 * tau_est)))
                if wi_brk.sum() >= 3:
                    brk_top2 = np.sort(norm_a[wi_brk])[-2:]
                    val_b = float(np.mean(brk_top2))
                    if val_b > 1.0:
                        a_brk_imu = val_b
                        imu_brakes.append((abs(thr), a_brk_imu))

        step_info = dict(
            maneuver=s.name, throttle=round(float(thr), 2), hold_s=round(float(hold_s), 2),
            v_steady_cam_fts=round(v_ss_fit if np.isfinite(v_ss_fit) else v_ss, 2),
            a_peak_cam_fts2=round(a_pk_cam, 2) if np.isfinite(a_pk_cam) else None,
            t_rise_90_cam_s=round(t90_cam, 3) if t90_cam is not None else None,
            a_brake_cam_fts2=round(a_brk_cam, 2) if np.isfinite(a_brk_cam) else None,
            a_peak_imu_fts2=round(a_pk_imu_norm, 2) if a_pk_imu_norm is not None else None,
            a_brake_imu_fts2=round(a_brk_imu, 2) if a_brk_imu is not None else None,
        )
        per_step.append(step_info)
        if np.isfinite(a_pk_cam) and (best_step is None or abs(thr) > abs(best_step["throttle"]) or
                                      (abs(thr) == abs(best_step["throttle"]) and thr > 0)):
            best_step = step_info

    imu_x_reversed = bool(imu_x_signed_peaks and np.median(imu_x_signed_peaks) < -2.0)
    top_thr = max((t for t, _ in cam_a_peaks), default=None)
    a_cam_max = float(np.median([a for t, a in cam_a_peaks if abs(t - top_thr) < 0.05])) if top_thr else None
    top_thr_i = max((t for t, _ in imu_a_norm_peaks), default=None)
    a_imu_max = float(np.median([a for t, a in imu_a_norm_peaks if abs(t - top_thr_i) < 0.05])) if top_thr_i else None
    top_thr_bc = max((t for t, _ in cam_brakes), default=None)
    a_brake_cam = float(np.median([a for t, a in cam_brakes if abs(t - top_thr_bc) < 0.05])) if top_thr_bc else None
    top_thr_bi = max((t for t, _ in imu_brakes), default=None)
    a_brake_imu = float(np.median([a for t, a in imu_brakes if abs(t - top_thr_bi) < 0.05])) if top_thr_bi else None
    return dict(
        model_v_max_fts=v_peak_model,
        model_a_max_fts2=a_max_model,
        model_t_rise_90_s=t_rise_90_model,
        model_t_rise_63_s=t_rise_63_model,
        model_a_brake_fts2=a_brake_model,
        obs_top_throttle=round(top_thr, 2) if top_thr is not None else None,
        cam_a_peak_max_fts2=a_cam_max,
        cam_t_rise_90_s=float(np.median(cam_rise90)) if cam_rise90 else None,
        cam_a_brake_fts2=a_brake_cam,
        imu_a_peak_max_fts2=a_imu_max,
        imu_a_brake_fts2=a_brake_imu,
        imu_cam_ratio=float(np.median(imu_cam_ratios)) if imu_cam_ratios else None,
        imu_x_reversed=imu_x_reversed,
        imu_acc_act_lag_s=float(np.median(imu_onsets)) if imu_onsets else None,
        per_step=per_step,
    )


def fit_run(run, segs, prior, say=print):
    """The whole fit. Returns the numbers for fit.json, the plant numbers
    and delays to replay with, the noise measurements, linear dynamics,
    alignment checks, and warnings about the data."""
    num = dict(prior, half_track_ft=run.half_track)
    num.setdefault("d_cam", NOMINAL_DELAY)
    num.setdefault("d_imu", NOMINAL_LAG["act_lag"])
    res, warnings = {}, []
    noise = measure_noise(run, segs)
    sig_p = noise["pos"] if np.isfinite(noise["pos"]) and noise["n_pos"] >= 10 else 0.2
    L = [s for s in segs if s.kind == "throttle" and s.travel >= MOVED_FT and len(s.tc)]
    S = [s for s in segs if s.kind == "spin" and run.has_imu and len(s.tc) and len(s.ti) >= 10]
    A = [s for s in segs if s.kind == "arc" and s.travel >= MOVED_FT and len(s.tc)]
    path_based = "" if run.has_imu else " Path-based: no IMU in this run."

    # ── Automatic sign & frame handedness checks (flips internally if inverted so fits still succeed) ──
    align = check_alignment(run, segs, S, A, noise, sig_p, warnings)

    # ── Turn only: the gyro against the replayed yaw rate ──
    spin_direct = {}
    if S:
        d = direct_spin(S, noise["gyro_bias"]) or {}
        spin_direct = d
        num.update({k: d[k] for k in ("yaw_gain", "alpha", "d_imu") if d.get(k) is not None and np.isfinite(d[k]) and d[k] > 0})
        spin_levels = {round(abs(trn), 2) for s in S for _, _, _, trn in s.holds if abs(trn) > ZERO}
        can_see_cap = len(spin_levels) >= 2 or max(spin_levels, default=0.0) >= 0.95
        if can_see_cap:
            num["yaw"] = 1.05 * d["top"] if d.get("top") else num["yaw"]
            spin_fit_names = ["yaw_gain", "yaw", "alpha", "d_imu"]
        else:
            # Single spin level below 1.0 cannot separate yaw_gain from yaw cap: hold yaw cap high
            num["yaw"] = max(prior["yaw"], 1.5 * d.get("top", 0.5))
            spin_fit_names = ["yaw_gain", "alpha", "d_imu"]
        sig_g = max(noise["gyro"], 0.01) if np.isfinite(noise["gyro"]) else 0.05
        sig, rms, _, _ = fit_group(S, num, spin_fit_names, "gyro", sig_g, noise["gyro_bias"])
        say(f"  gyro: {len(S)} spins in place, residual {rms:.1f} x gyro noise")
        # Is the yaw cap ever what holds the replay back? If not, the spins only say it is at least what they reached.
        cap = YAW_RATE_MAX * num["yaw"]
        om = np.concatenate([np.abs(replay_cols(s, num)[0]["omega_rps"][:, 0]) for s in S])
        capped, top = (can_see_cap and np.mean(om > 0.99 * cap) * len(om) * 0.01 > 0.15), float(om.max())
        how = f"simulator fitted to the gyro of {len(S)} spins in place"
        res["yaw_gain"] = judged("yaw_gain", num["yaw_gain"], sig["yaw_gain"], direct=d.get("yaw_gain"), how=how)
        res["alpha"] = judged("alpha", num["alpha"], sig["alpha"], direct=d.get("alpha"), how=how + " (the ramp of the yaw rate)")
        if capped and "yaw" in sig and np.isfinite(sig["yaw"]):
            res["yaw"] = judged("yaw", num["yaw"], sig["yaw"], direct=d.get("top"), how=how + " (where the yaw rate stops rising)")
        else:
            note_cap = ("At least this: only one spin level (< 1.0) was tested, so the yaw cap cannot be separated from yaw_gain."
                        if not can_see_cap else "At least this: the spins never ran into a cap, so it may be higher.")
            res["yaw"] = judged("yaw", top / YAW_RATE_MAX, 0.0, quality="bound", how=how, note=note_cap)
            num["yaw"] = max(prior["yaw"], 1.02 * top / YAW_RATE_MAX)
        res["delay_imu"] = entry(num["d_imu"], sig["d_imu"], "measured" if sig["d_imu"] < 0.03 else "weak", unit="s",
                                 direct=d.get("d_imu"), how="command sent to the gyro moving (command delay + IMU link)")
        if d.get("left_right") is not None:
            res["spin_left_right"] = entry(d["left_right"], None, "measured", unit="share",
                                           how="steady yaw rate turning left over turning right, minus 1",
                                           note="The simulator has no such number; a large one argues for a wider yaw_gain.")
        res["spin_rates_direct"] = {"ccw": d.get("rates_ccw", {}), "cw": d.get("rates_cw", {})}
    else:
        why = ("no spin-in-place maneuvers in this run" if run.has_imu else
               "needs a gyro: no IMU in this run, and the camera gives no heading while the robot turns on the spot")
        for name in ("yaw", "alpha"):
            res[name] = entry(None, None, "not measured", note=why, unit=REAL[name][1])
        res["delay_imu"] = entry(None, None, "not measured", note=why, unit="s")
        res["spin_rates_direct"] = {"ccw": {}, "cw": {}}

    # ── Throttle only, then throttle and arcs together: the camera path against the replayed path ──
    names, d, da, spin_gain = [], {}, {}, num["yaw_gain"]
    if L:
        d = direct_throttle(run, L, sig_p)
        names = ["v_max", "tau", "grip", "pull", "d_cam"]
        if "v_max" not in d and d.get("n_rev", 0) > 0 and d.get("n_fwd", 0) == 0:
            # only reverse drives: reverse cannot be told from top speed
            names[0] = "reverse"
        else:
            if "v_max" in d:
                num["v_max"] = d["v_max"]
            if d.get("n_fwd", 0) >= 2 or d.get("n_rev", 0) >= 2:
                names.append("deadband")
                num["deadband"] = d["deadband"] if d.get("deadband") is not None else num["deadband"]
            if d.get("n_rev", 0):
                names.append("reverse")
                num["reverse"] = d.get("reverse", num["reverse"])
        if d.get("delay") is not None:
            num.update(d_cam=float(np.clip(d["delay"], 0.02, 0.5)), tau=float(np.clip(d["tau"], 0.02, 1.0)))
        sig, rms, sigma_of_sum, allowed = fit_group(L, num, names, "path", sig_p)
    group, arcs_apart = L, ""
    if A:
        # The arcs lean on the throttle numbers (speed in the arc against speed in a straight line), so they are
        # fitted together with them: the uncertainty of one then carries into the other.
        da = direct_arc(A, num, sig_p)
        alone = (dict(num), sig, rms, sigma_of_sum, allowed) if L else None
        num.update({k: float(np.clip(da[k], *LIMITS[k][:2])) for k in ("yaw_gain", "bleed") if da[k] is not None and np.isfinite(da[k])})
        # With no spins to say how fast the robot swings into a turn, the arcs have to be allowed their own answer,
        # or a wrong one bends the delay and tau to make up for it. It is not reported as a measurement.
        arc_names = ["bleed", "yaw_gain"] + ([] if S else ["alpha"])
        group, names = L + A, names + arc_names
        sig, rms, sigma_of_sum, allowed = fit_group(group, num, names, "path", sig_p)
        if L and rms > 1.5 * max(alone[2], 1.0):
            # The arcs do not move the way the model does (a robot that slides, say). Take the throttle numbers
            # from the straight drives alone, and fit the arcs by themselves so they cannot bend them.
            arcs_apart = (f" The arcs do not fit: with them the path fit is {rms:.1f} x the camera noise off, without them "
                          f"{alone[2]:.1f} x. A robot that slides in its turns does this, and so does a way of turning the "
                          f"simulator's model does not have. They were fitted apart from the straight drives.")
            keep = {k: num[k] for k in arc_names}
            num.update(alone[0], **keep)
            sig_arc = fit_group(A, num, arc_names, "path", sig_p)[0]
            group, names = L, names[:-len(arc_names)]
            sig, rms, sigma_of_sum, allowed = dict(alone[1], **sig_arc), alone[2], alone[3], alone[4]
    if L:
        # Grip acts through a limit (the hardest acceleration), and a slow drive response hides it. The search can
        # stop where grip no longer matters, short of the best fit: look along grip itself and start again from there.
        grips = np.linspace(0.1, 1.5 * TRAINS_OVER["grip"][1], 33)
        g_lo, g_hi, g_best = allowed("grip", grips)
        if not g_lo <= num["grip"] <= g_hi:
            num["grip"] = g_best
            again = fit_group(group, num, names, "path", sig_p)
            sig, rms, sigma_of_sum, allowed = dict(sig, **again[0]), again[1], again[2], again[3]
            g_lo, g_hi, g_best = allowed("grip", grips)
    if A and not S:
        res["alpha"]["note"] += (f" (Inside the path fit the arcs were given their own value, {num['alpha']:.2f} +- "
                                 f"{sig['alpha']:.2f}: too rough to report, and not used in the replay.)")
        num["alpha"] = prior["alpha"]
    if L or A:
        say(f"  camera path: {len(L)} throttle-only maneuvers and {len(A)} arcs, residual {rms:.1f} x camera noise")
    how = f"simulator fitted to the camera path of {len(L)} throttle-only maneuvers" + (f" and {len(A)} arcs" if A else "")

    if L:
        ext = "" if d["top_level"] >= 0.95 else f"Extrapolated: the hardest throttle driven was {d['top_level']:.2f}."
        if "v_max" in sig:
            res["v_max"] = judged("v_max", num["v_max"], sig["v_max"], direct=d.get("v_max"), how=how, note=ext)
        if "reverse" in sig:
            back = num["v_max"] * V_MAX_FT * (num["reverse"] - num["deadband"]) / (1 - num["deadband"])
            res["reverse"] = judged("reverse", num["reverse"], sig["reverse"], direct=d.get("reverse"), how=how, unit="ft/s backwards",
                                    real=back, note="" if "v_max" in sig else "No forward drive in this run: this is reverse "
                                    "speed over the top speed assumed beforehand.")
            res["reverse"]["real_sigma"] = None
        if "deadband" in sig:
            res["deadband"] = judged("deadband", num["deadband"], sig["deadband"], direct=d.get("deadband"), how=how,
                                     unit="share of throttle")
        res["tau"] = judged("tau", num["tau"], sig["tau"], direct=d["tau"], how=how + " (the shape of each start and stop)")
        if g_hi >= grips[-1] - 1e-9:
            res["grip"] = judged("grip", g_lo, 0.0, quality="bound", how=how + " (the hardest acceleration)",
                                 note="At least this: the drive response (tau), not traction, set the hardest acceleration, so "
                                      "the data cannot tell this value from any higher one.")
            num["grip"] = max(prior["grip"], g_lo)
        else:
            wide = max(sig["grip"] if np.isfinite(sig["grip"]) else 0.0, (g_hi - g_lo) / 4)
            res["grip"] = judged("grip", num["grip"], wide, how=how + " (the hardest acceleration)",
                                 note="Acceleration limit only. The simulator uses the same number for sideways slip.")
        res["pull"] = judged("pull", num["pull"], sig["pull"], how=how + " (how the path curves)",
                             real=num["pull"] * num["yaw"] * YAW_RATE_MAX, note=(
                                 f"Real value is the yaw rate picked up at full throttle. As a share it assumes a yaw cap of "
                                 f"{num['yaw']:.2f}; what the path measures is pull x yaw cap." + path_based))
        res["pull"]["unit"] = "rad/s at full throttle"
        res["pull"]["real_sigma"] = sig["pull"] * num["yaw"] * YAW_RATE_MAX if np.isfinite(sig["pull"]) else None
        res["delay_total"] = entry(num["d_cam"], sig["d_cam"], "measured" if sig["d_cam"] < 0.03 else "weak", unit="s", direct=d["delay"],
                                   how="command sent to the camera position moving (act_lag + obs_lag), from the same fit")
        both = sigma_of_sum("d_cam", "tau")
        res["lag_plus_tau"] = entry(num["d_cam"] + num["tau"], both, "measured" if both < 0.03 else "weak", unit="s",
                                    direct=None if (d["delay"] is None or d["tau"] is None) else d["delay"] + d["tau"],
                                    how="sum of delay_total and tau: how far behind its commands the robot runs",
                                    note="Better determined than either part: a later start and a slower response look alike.")
        res["speeds_direct"] = {k: {str(l): float(np.median(v)) for l, v in sorted(lv.items())} for k, lv in d["speeds"].items()}
        res.setdefault("v_max", entry(None, None, "not measured", unit=REAL["v_max"][1],
                                      note="no forward throttle maneuvers in this run (only reverse drives)"))
    else:
        for name in ("v_max", "reverse", "deadband", "tau", "grip", "pull"):
            res.setdefault(name, entry(None, None, "not measured", note="no throttle-only maneuvers in this run",
                                       unit=REAL.get(name, (1, ""))[1]))
        res["delay_total"] = entry(None, None, "not measured", note="no throttle-only maneuvers in this run", unit="s")
        res["speeds_direct"] = {"fwd": {}, "rev": {}}
    for name in ("reverse", "deadband"):
        res.setdefault(name, entry(None, None, "not measured", unit="share",
                                   note="needs reverse drives" if name == "reverse" else "needs two or more throttle levels"))

    if A:
        res["bleed"] = judged("bleed", num["bleed"], sig["bleed"], direct=da["bleed"],
                              how=how + " (speed in the arc against speed in a straight line)", unit="share of speed at the yaw cap",
                              note=f"Assumes a yaw cap of {num['yaw']:.2f}; what the arcs measure is bleed / yaw cap = "
                                   f"{num['bleed'] / num['yaw']:.3f}." + path_based + arcs_apart)
        arc = judged("yaw_gain", num["yaw_gain"], sig["yaw_gain"], direct=da["yaw_gain"], how=how + " (how tightly the arcs curve)",
                     note=("Turn rate while driving, from the path. Assumes the arcs stayed under the yaw cap." + path_based
                           + arcs_apart).strip())
        if arcs_apart:
            res["bleed"]["quality"] = "weak"
            warnings.append(arcs_apart.strip())
        if S:
            res["yaw_gain_arc"] = arc
            if abs(num["yaw_gain"] - spin_gain) > 0.1 * spin_gain + 3 * (arc["sigma"] or 0):
                res["yaw_gain_arc"]["note"] += " Differs from the spins in place: the simulator has one number for both."
            num["yaw_gain"] = spin_gain
        else:
            res["yaw_gain"] = arc
    else:
        res["bleed"] = entry(None, None, "not measured", note="no arc maneuvers in this run", unit="share")
        res.setdefault("yaw_gain", entry(None, None, "not measured", unit=REAL["yaw_gain"][1],
                                         note="no arcs in this run" + ("" if run.has_imu else ", and no IMU for the spins")))

    # ── Linear acceleration, 0->90% rise time, braking, and IMU accel cross-check ──
    dyn = measure_linear_dynamics(run, L, num, noise) if L else None
    if dyn:
        vmax_qual = res.get("v_max", {}).get("quality")
        tau_qual = res.get("tau", {}).get("quality")
        res["a_max"] = entry(dyn["model_a_max_fts2"], None, "measured" if vmax_qual == "measured" else "weak",
                             unit="ft/s^2", real=dyn["model_a_max_fts2"],
                             direct=dyn["cam_a_peak_max_fts2"],
                             how="peak full-throttle linear acceleration from fitted plant (camera & IMU cross-checked)",
                             note=(f"Camera peak {dyn['cam_a_peak_max_fts2']:.1f} ft/s^2" if dyn["cam_a_peak_max_fts2"] else "") +
                                  (f"; IMU peak {dyn['imu_a_peak_max_fts2']:.1f} ft/s^2" if dyn["imu_a_peak_max_fts2"] else ""))
        res["t_rise_90"] = entry(dyn["model_t_rise_90_s"], None, "measured" if tau_qual == "measured" else "weak",
                                 unit="s", direct=dyn["cam_t_rise_90_s"],
                                 how="0 to 90% speed rise time on a full-throttle step")
        if dyn["cam_a_brake_fts2"] is not None or dyn["model_a_brake_fts2"] is not None:
            res["a_brake"] = entry(dyn["cam_a_brake_fts2"] or dyn["model_a_brake_fts2"], None, "measured",
                                   unit="ft/s^2", direct=dyn["imu_a_brake_fts2"],
                                   how="braking / roll-out deceleration when throttle returns to zero")
        if dyn.get("imu_x_reversed"):
            warnings.append("IMU linear_acceleration.x is NEGATIVE during forward acceleration (IMU X-axis points backward).")

    # ── Splitting the delay, as far as the data allows ──
    # Prefer IMU-based split whenever live IMU onset is measured (ros_bridge stamps after YOLO, not at shutter).
    total, imu = res["delay_total"], res["delay_imu"]
    if imu["value"] is None and dyn and dyn.get("imu_acc_act_lag_s") is not None:
        imu = entry(dyn["imu_acc_act_lag_s"], None, "weak", unit="s",
                    how="command sent to IMU accelerometer onset on throttle steps")
        res["delay_imu"] = imu
        num["d_imu"] = float(dyn["imu_acc_act_lag_s"])
    stamped = run.pos_stamp_age > 0.015
    if total["value"] is not None and imu["value"] is not None:
        act_v = float(imu["value"])
        obs_v = max(0.0, float(total["value"]) - act_v)
        res["act_lag"] = entry(act_v, imu["sigma"], "bound" if imu["quality"] != "weak" else "weak", unit="s",
                               how="command sent to IMU onset (cmd -> radio -> treads + IMU link)",
                               note="At most this: includes the IMU telemetry link delay (~10-45 ms).")
        res["obs_lag"] = entry(obs_v, math.hypot(total["sigma"] or 0, imu["sigma"] or 0) if (total["sigma"] or imu["sigma"]) else None,
                               "bound" if imu["quality"] != "weak" else "weak", unit="s",
                               how="delay_total minus IMU onset delay (camera + detector + homography)",
                               note="At least this, for the same reason.")
    elif total["value"] is not None and stamped:
        res["obs_lag"] = entry(run.pos_stamp_age, None, "weak", unit="s", how="arrival time minus the position message's own stamp",
                               note="Right only if that stamp is when the frame was taken; it misses the camera's own delay.")
        res["act_lag"] = entry(max(0.0, total["value"] - run.pos_stamp_age), total["sigma"], "weak", unit="s",
                               how="delay_total minus obs_lag")
    else:
        why = ("Only their sum is measured (delay_total): the position messages are stamped when they are sent, not when "
               "the frame was taken, and there is no IMU onset to time the command alone.")
        res["act_lag"] = entry(None, None, "not measured", unit="s", note=why)
        res["obs_lag"] = entry(None, None, "not measured", unit="s", note=why)

    # ── Sensors ──
    res["pos_noise"] = entry(noise["pos"], 1.17 * noise["pos"] / math.sqrt(2 * noise["n_pos"]) if noise["n_pos"] else None,
                             "measured" if noise["n_pos"] >= 10 else "not measured", unit="ft",
                             how=f"scatter of {noise['n_pos']} camera fixes while standing still (per axis)")
    res["dropout"] = entry(noise["dropout"], math.sqrt(max(noise["dropout"], 0.005) / noise["frames"]), "measured", unit="share of frames",
                           how=f"camera frames missing or coasting, at one frame per {noise['period'] * 1000:.0f} ms")
    res["camera_period"] = entry(noise["period"], None, "measured", unit="s", how="median time between position messages")
    if run.has_imu and np.isfinite(noise["gyro"]):
        res["gyro_noise"] = entry(noise["gyro"], None, "measured", unit="rad/s", how="gyro scatter while standing still",
                                  note=f"Bias {noise['gyro_bias']:+.4f} rad/s.")
        res["hdg_noise"] = entry(noise["yaw"], None, "measured", unit="rad", how="IMU yaw scatter while standing still",
                                 note=f"Yaw drifts {noise['yaw_drift']:+.4f} rad/s while standing still.")
        res["accel_noise"] = entry(noise["acc"], None, "measured" if np.isfinite(noise["acc"]) else "not measured",
                                   unit="m/s^2", how="accelerometer scatter while standing still")
    else:
        why = "no IMU in this run" if not run.has_imu else "no standing-still stretch with IMU samples"
        for name, unit in (("gyro_noise", "rad/s"), ("hdg_noise", "rad"), ("accel_noise", "")):
            res[name] = entry(None, None, "not measured", unit=unit, note=why)
    res["side_slip"] = entry(None, None, "not measured", unit="rad",
                             note="Needs a heading that does not come from the path itself." if not run.has_imu else "")
    return res, num, noise, dyn, align, warnings


# ─── Replay: the same commands through the simulator ──────────────────────

def both_replays(run, segs, num):
    """Each segment's commands through the simulator from rest at the origin,
    column 0 with the fitted numbers and column 1 with the nominal ones.
    Stretches cut from one free drive share one replay."""
    nominal, done = dict(NOMINAL, half_track_ft=run.half_track), {}
    for s in segs:
        if len(s.tc) and id(s.tc) not in done:
            done[id(s.tc)] = plant.simulate(s.tc, s.left, s.right, (0.0, 0.0, 0.0), t_out=s.sg,
                                            **{k: np.array([num[k], nominal[k]]) for k in NOMINAL})
        s.out = done.get(id(s.tc)) if len(s.tc) else None


def start_headings(run, segs, num):
    """The heading each maneuver started with: the turn that lines the fitted
    replay up with the measured path (free driving: with the first second of
    each stretch). Where the robot does not travel, the IMU's yaw if there is
    one. Returns the IMU yaw's offset from the arena frame over time, as
    (times, offsets) from the throttle-only maneuvers, and over all of them
    its mean and how much it wanders."""
    offs, straight = [], []
    for s in segs:
        if s.travel >= MOVED_FT and s.out is not None:
            s.th0 = path_error(s, s.out["x_ft"][:, 0], s.out["y_ft"][:, 0], num["d_cam"], s.lo + 1.0 if s.warm else None)[1]
            if s.warm:      # free driving has no standing start to share: the nominal replay gets its own best turn
                s.th0_nominal = path_error(s, s.out["x_ft"][:, 1], s.out["y_ft"][:, 1], NOMINAL_DELAY, s.lo + 1.0)[1]
            if run.has_imu and len(s.ti) and not s.warm:
                offs.append(float(wrap(s.th0 - np.interp(s.t_go, s.ti, s.yaw))))
                if s.kind == "throttle":
                    straight.append((s.t_go, offs[-1]))
    off = float(np.arctan2(np.mean(np.sin(offs)), np.mean(np.cos(offs)))) if offs else 0.0
    for s in segs:
        if run.has_imu and len(s.ti) and not (s.travel >= MOVED_FT and s.out is not None):
            s.th0 = float(np.interp(s.t_go, s.ti, s.yaw)) + off
    track = (np.array([t for t, _ in straight]), off + wrap(np.array([o for _, o in straight]) - off)) if straight else None
    return track, off, (mad(wrap(np.array(offs) - off)) if len(offs) > 1 else None)


def placed(seg, out, col, delay, t):
    """Column `col` of a replay put on the floor at times t: turned by the
    start heading and moved to the measured start. Returns x, y, heading."""
    at = lambda key, when: np.interp(np.asarray(when) - delay, seg.sg, out[key][:, col])
    x, y = at("x_ft", t), at("y_ft", t)
    if seg.warm:
        x, y = x - at("x_ft", seg.lo), y - at("y_ft", seg.lo)
    th0 = getattr(seg, "th0_nominal", seg.th0) if col == 1 else seg.th0
    c, s = math.cos(th0), math.sin(th0)
    return seg.p0[0] + c * x - s * y, seg.p0[1] + s * x + c * y, th0 + at("heading_rad", t)


def replay(run, segs, num):
    """Every segment's commands through the simulator with the fitted numbers
    and with the nominal ones, from the measured start. Returns the rows of
    replay.csv and one summary per maneuver."""
    rows, summary = [], []
    for s in segs:
        fine, out = s.sg[(s.sg >= s.lo) & (s.sg <= s.hi)], s.out
        if out is not None:
            fit, nom = placed(s, out, 0, num["d_cam"], s.tp), placed(s, out, 1, NOMINAL_DELAY, s.tp)
            s.plot = SimpleNamespace(fit=placed(s, out, 0, num["d_cam"], fine)[:2], nom=placed(s, out, 1, NOMINAL_DELAY, fine)[:2])
        else:
            fit = nom = [np.full(len(s.tp), v) for v in (s.p0[0], s.p0[1], s.th0)]
            s.plot = SimpleNamespace(fit=fit[:2], nom=nom[:2])
        s.plot.e_fit = e_fit = np.hypot(s.pxy[0] - fit[0], s.pxy[1] - fit[1])
        s.plot.e_nom = e_nom = np.hypot(s.pxy[0] - nom[0], s.pxy[1] - nom[1])
        hdg = np.full(len(s.tp), np.nan)
        if run.has_imu and len(s.ti) > 2:
            # the IMU's change of heading since the start, read at the moment each camera fix shows, on the fitted start
            shift = num["d_cam"] - num["d_imu"]
            hdg = (placed(s, out, 0, num["d_cam"], [s.t_go])[2] if out is not None else s.th0) \
                + np.interp(s.tp - shift, s.ti, s.yaw) - np.interp(s.t_go - shift, s.ti, s.yaw)
        for i in range(len(s.tp)):
            rows.append([s.tp[i] + run.t0, s.name, s.kind, s.pxy[0, i], s.pxy[1, i], hdg[i], fit[0][i], fit[1][i], fit[2][i],
                         e_fit[i], nom[0][i], nom[1][i], nom[2][i], e_nom[i]])
        seen = np.isfinite(hdg).any()
        summary.append(dict(maneuver=s.name, kind=s.kind, seconds=round(float(s.hi - s.lo), 2), travel_ft=round(s.travel, 1),
                            fit_typical_ft=float(np.median(e_fit)), fit_worst_ft=float(e_fit.max()),
                            nominal_typical_ft=float(np.median(e_nom)), nominal_worst_ft=float(e_nom.max()),
                            fit_heading_worst_rad=float(np.nanmax(np.abs(wrap(hdg - fit[2])))) if seen else None,
                            nominal_heading_worst_rad=float(np.nanmax(np.abs(wrap(hdg - nom[2])))) if seen else None))
    return rows, summary


def side_slip(run, segs, num, track, sigma):
    """Sideways over forward travel in the steady part of each arc, from the
    camera's travel against the IMU's heading (set on the arena frame by the
    straight drives before and after). Returns, for the arc where it stands
    out most from the camera noise: the slip angle, its one-sigma noise, the
    sideways acceleration (speed x yaw rate) and the arc's name."""
    worst = None
    shift = num["d_cam"] - num["d_imu"]
    for s in segs:
        if s.kind != "arc" or not hasattr(s, "ti") or len(s.ti) < 10 or track is None:
            continue
        for t_on, t_off, _, _ in s.holds:
            w = np.nonzero((s.tp > t_on + num["d_cam"] + 0.4 * (t_off - t_on)) & (s.tp < t_off))[0]
            if len(w) < 6:
                continue
            dt_span = float(s.tp[w][-1] - s.tp[w][0])
            if dt_span <= 0.05:
                continue
            gm = (s.ti > s.tp[w][0]) & (s.ti < s.tp[w][-1])
            if not gm.any():
                continue
            mid = 0.5 * (s.tp[w][1:] + s.tp[w][:-1])
            hdg = np.interp(mid - shift, s.ti, s.yaw) + np.interp(s.t_go, *track)
            step = np.diff(s.pxy[:, w], axis=1)
            fwd = float(np.sum(step[0] * np.cos(hdg) + step[1] * np.sin(hdg)))
            side = float(np.sum(-step[0] * np.sin(hdg) + step[1] * np.cos(hdg)))
            om = float(np.median(s.gyro[gm]))
            slip = math.atan2(side, abs(fwd))
            noise = math.hypot(2.0 * sigma / max(abs(fwd), 0.1), 0.03)      # camera scatter over the travel, and the heading offset
            if worst is None or abs(slip) / noise > abs(worst[0]) / worst[1]:
                worst = (slip, noise, abs(fwd / dt_span * om), s.name)
    return worst


# ─── Pictures and words ───────────────────────────────────────────────────

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
C_FIT, C_NOM, C_MEAS = "#2a78d6", "#eb6834", "#8b8a85"     # fitted, nominal, measured (ink grey: it is the reference)


def draw(run, segs, noise, path):
    """replay.png: the paths on the floor, and the error of each replay over time."""
    import warnings as py_warnings
    import matplotlib
    matplotlib.use("Agg")
    with py_warnings.catch_warnings():
        py_warnings.simplefilter("ignore")                         # a second matplotlib on this PC makes it complain about 3D axes
        import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw=dict(width_ratios=[1, 1.35]), facecolor=SURFACE)
    for a in (ax, bx):
        a.set_facecolor(SURFACE)
        a.grid(True, color=GRID, linewidth=0.6)
        a.set_axisbelow(True)
    drive = [s for s in segs if s.kind != "still"] or segs
    if not drive:
        ax.text(0.5, 0.5, "No segments to plot", ha="center", va="center", transform=ax.transAxes, color=MUTED)
        bx.text(0.5, 0.5, "No segments to plot", ha="center", va="center", transform=bx.transAxes, color=MUTED)
        fig.suptitle(f"{run.name}: no segments recorded", x=0.01, ha="left", fontsize=12)
        fig.savefig(path, dpi=110, facecolor=SURFACE)
        plt.close(fig)
        return
    for n, s in enumerate(drive):
        lab = lambda text: text if n == 0 else None
        ax.plot(*s.pxy, ".", color=C_MEAS, markersize=3, label=lab("camera (measured)"), zorder=2)
        ax.plot(*s.plot.nom, color=C_NOM, linewidth=1.6, label=lab("simulator, nominal numbers"), zorder=3)
        ax.plot(*s.plot.fit, color=C_FIT, linewidth=1.6, label=lab("simulator, fitted numbers"), zorder=4)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x, ft")
    ax.set_ylabel("y, ft")
    ax.set_title("Where the robot went, and where the simulator puts it", loc="left", fontsize=11, pad=24)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, markerscale=3, borderaxespad=0.2)

    # Error over time, maneuvers set side by side. A running median over 9 fixes takes the camera's own
    # scatter out of the lines, so what is left is the replay being in the wrong place.
    smooth = lambda e: (
        np.asarray(e, dtype=float)
        if len(e) == 0
        else np.median(np.lib.stride_tricks.sliding_window_view(np.pad(e, 4, mode="edge"), 9), axis=1)
    )
    at, ticks = 0.0, []
    for n, s in enumerate(drive):
        t = s.tp - s.lo + at
        bx.plot(t, np.maximum(smooth(s.plot.e_nom), 0.03), color=C_NOM, linewidth=1.6, label="nominal numbers" if n == 0 else None)
        bx.plot(t, np.maximum(smooth(s.plot.e_fit), 0.03), color=C_FIT, linewidth=1.6, label="fitted numbers" if n == 0 else None)
        ticks.append((at + 0.5 * (s.hi - s.lo), s.name))
        at += s.hi - s.lo + 0.4
        bx.axvline(at - 0.2, color=GRID, linewidth=0.8)
    if np.isfinite(noise["pos"]) and noise["pos"] > 1e-4:
        bx.axhline(noise["pos"] * 1.18, color=MUTED, linewidth=0.8)
        bx.text(at, noise["pos"] * 1.18, " camera\n noise", color=MUTED, va="center", fontsize=8)
    bx.set_yscale("log")
    bx.set_xlim(0, max(at, 1.0))
    every = max(1, len(ticks) // 40)
    bx.set_xticks([x for x, _ in ticks[::every]])
    bx.set_xticklabels([name for _, name in ticks[::every]], rotation=90, fontsize=7)
    bx.grid(False, axis="x")
    bx.set_ylabel("distance between camera and replay, ft (log scale, 9-fix running median)")
    bx.set_title("How far each replay is from the camera, maneuver by maneuver", loc="left", fontsize=11, pad=24)
    bx.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, borderaxespad=0.2)
    fig.suptitle(f"{run.name}: the logged commands replayed in the simulator", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 0.98, 0.96))
    fig.savefig(path, dpi=110, facecolor=SURFACE)
    plt.close(fig)


def simulator_table(res):
    """Each simulator number against its nominal value and the range it is
    trained over, with a suggested range: the measurement with a margin."""
    total = res["delay_total"]
    rows = {k: res[k] for k in PLANT_KEYS + ["act_lag", "obs_lag", "pos_noise", "hdg_noise", "dropout"] if k in res}
    table = {}
    for name, e in list(rows.items()) + [("act_lag + obs_lag", total)]:
        if name == "act_lag + obs_lag":
            lo, hi = (TRAINS_OVER["act_lag"][0] + TRAINS_OVER["obs_lag"][0], TRAINS_OVER["act_lag"][1] + TRAINS_OVER["obs_lag"][1])
            margin = MARGIN["lag"]
        else:
            lo, hi = TRAINS_OVER[name]
            margin = MARGIN[name]
        row = dict(measured=e["value"], sigma=e["sigma"], quality=e["quality"], nominal=(lo + hi) / 2, trains_over=[lo, hi],
                   inside=None, suggest=[lo, hi], verdict="not measured: keep the range")
        v = e["value"]
        if v is not None and e["quality"] != "not measured":
            m = max(margin, 3 * (e["sigma"] or 0.0))
            if e["quality"] == "bound" and name in ("yaw", "grip", "obs_lag"):        # "at least"
                row.update(inside=bool(v <= hi), suggest=[round(max(0.0, min(lo, v) if v < lo else max(lo, v - m)), 3), round(max(hi, v + m), 3)],
                           verdict="at least the measured value" + ("" if v <= hi else ": ABOVE the range"))
            elif e["quality"] == "bound":                                             # act_lag: "at most"
                row.update(inside=bool(v >= lo), suggest=[round(min(lo, max(0.0, v - m)), 3), round(min(hi, v + m) if v >= lo else v + m, 3)],
                           verdict="at most the measured value" + ("" if v >= lo else ": BELOW the range"))
            else:
                s_lo, s_hi = (-(abs(v) + m), abs(v) + m) if name == "pull" else (v - m, v + m)
                if name not in ("pull",):
                    s_lo = max(0.0, s_lo)
                row.update(inside=bool(lo <= v <= hi), suggest=[round(s_lo, 3), round(s_hi, 3)],
                           verdict="inside" if lo <= v <= hi else ("BELOW the range" if v < lo else "ABOVE the range"))
                if e["quality"] == "weak":
                    row["verdict"] += " (weakly determined)"
            if name in ("pull", "bleed") and res["yaw"]["quality"] != "measured":
                row["verdict"] += "; as a share of the yaw cap it assumes the cap, which was not measured"
        table[name] = row
    return table


def write_report(run, res, table, summary, overall, noise, extras, warnings, path):
    """report.md: what was measured, against what the simulator assumes."""
    f = lambda v, n=3: "n/a" if (v is None or not np.isfinite(v)) else f"{v:.{n}f}"
    pm = lambda e, key="value", sk="sigma": ("not measured" if e[key] is None else
                                             f"{'>= ' if e['quality'] == 'bound' and e is not res.get('act_lag') else ''}"
                                             f"{'<= ' if e is res.get('act_lag') and e['quality'] == 'bound' else ''}"
                                             f"{e[key]:.3f}" + (f" +- {e[sk]:.3f}" if e[sk] else ""))
    out = [f"# {run.name}: the robot against the simulator", "",
           f"Source: `{run.source}`. IMU: {'yes' if run.has_imu else 'NO (everything that needs a gyro is marked not measured)'}. "
           f"{len(summary)} maneuvers. Written by `SIM2REAL/analyze.py`; every number is in `fit.json` with how it was obtained.", ""]
    out += [f"**WARNING. {w}**\n" for w in warnings]
    out += ["## The robot's numbers against the simulator", "",
           "Values are in the simulator's own terms (a share of its scale, or seconds), so they map straight onto "
           "`config.SAW_DR`. The simulator's nominal value is the middle of the range it trains over. "
           "The +- is one sigma from the fit; it does not cover ways the real robot differs from the simulator's model.", "",
           "| Number | Measured | In real units | Simulator nominal | Trains over | Verdict | Suggested range |",
           "|---|---|---|---|---|---|---|"]
    for name, row in table.items():
        e = res.get(name) or res["delay_total"]
        real = "" if e["real"] is None or e["unit"].startswith("share") or not e["unit"] else f"{e['real']:.3g} {e['unit']}"
        out.append(f"| `{name}` | {pm(e)} | {real} | {row['nominal']:.3f} | {row['trains_over'][0]:g} to {row['trains_over'][1]:g} | "
                   f"{row['verdict']} | {row['suggest'][0]:g} to {row['suggest'][1]:g} |")
    outside = [n for n, r in table.items() if r["inside"] is False]
    out += ["", ("**Outside the range the simulator trains over: " + ", ".join(f"`{n}`" for n in outside) + ".**") if outside
            else "Nothing measured falls outside the range the simulator trains over.", "",
            "Suggested range = measured value +- the larger of three sigma and a fixed margin per number (kept broad on purpose). "
            "A number that was not measured keeps its current range.", "", "## Other things measured", ""]
    for name in ("lag_plus_tau", "delay_imu", "yaw_gain_arc", "spin_left_right", "side_slip", "camera_period", "gyro_noise", "accel_noise"):
        e = res.get(name)
        if e and e["value"] is not None:
            out.append(f"- `{name}`: {pm(e)} {e['unit']}. {e['how'][:1].upper() + e['how'][1:]}. {e['note']}".rstrip())
    out += [f"- {x}" for x in extras]
    notes = [(n, e) for n, e in res.items() if isinstance(e, dict) and "quality" in e and (e["quality"] != "measured") and e["note"]]
    if notes:
        out += ["", "## Not measured, bounded or weak", ""]
        out += [f"- `{n}` ({e['quality']}): {e['note']}" for n, e in notes]
    chk = [(n, e) for n, e in res.items() if isinstance(e, dict) and e.get("direct") is not None and e.get("value") is not None]
    if chk:
        out += ["", "## Read straight off the data, as a check on the fit", "",
                "The same numbers without the simulator's model: steady speed per throttle level, steady yaw rate per turn "
                "level, circles through the arcs. They are rougher (short holds read low), but a large gap means the robot's "
                "response does not have the shape the simulator assumes.", "", "| Number | Fitted | Direct |", "|---|---|---|"]
        out += [f"| `{n}` | {e['value']:.3f} | {e['direct']:.3f} |" for n, e in chk]
    out += ["", "## How well the simulator replays the drive", "",
            f"The logged commands replayed through the simulator, from each maneuver's measured start, against the camera. "
            f"Fitted numbers: typically **{f(overall['fit_typical_ft'], 2)} ft** off, worst **{f(overall['fit_worst_ft'], 2)} ft**. "
            f"Nominal numbers (and the nominal {NOMINAL_DELAY:.3f} s delay): typically **{f(overall['nominal_typical_ft'], 2)} ft**, "
            f"worst **{f(overall['nominal_worst_ft'], 2)} ft**. Camera noise alone gives about {f(noise['pos'] * 1.18 if np.isfinite(noise['pos']) else None, 2)} ft.",
            "The start heading of each maneuver is the one that lines the fitted replay up with the measured path; the nominal "
            "replay starts from the same pose. Free driving (a flight of the policy) is replayed once from its start and scored "
            f"in {FREE_S:.0f} s stretches: each replay is laid on the camera position at the start of the stretch and turned to "
            "fit its first second, so the numbers say how far it strays in the seconds after. See `replay.png` and `replay.csv`.", "",
            "| Maneuver | Kind | Travel ft | Fitted typical / worst ft | Nominal typical / worst ft | Heading worst rad (fitted / nominal) |",
            "|---|---|---|---|---|---|"]
    for m in summary:
        hd = "n/a" if m["fit_heading_worst_rad"] is None else f"{m['fit_heading_worst_rad']:.2f} / {m['nominal_heading_worst_rad']:.2f}"
        out.append(f"| {m['maneuver']} | {m['kind']} | {m['travel_ft']:.1f} | {m['fit_typical_ft']:.2f} / {m['fit_worst_ft']:.2f} | "
                   f"{m['nominal_typical_ft']:.2f} / {m['nominal_worst_ft']:.2f} | {hd} |")
    Path(path).write_text("\n".join(out) + "\n")


def build_summary(run, res, num, dyn, align, table, overall, noise, segs, warnings):
    """Build the clean executive summary dict (saved to summary.json) and saw_policy.yaml patch."""
    def _val(name, key="value"):
        e = res.get(name)
        return e[key] if isinstance(e, dict) else None

    v_max_ratio = _val("v_max")
    v_max_fts = v_max_ratio * V_MAX_FT if v_max_ratio is not None else None
    v_max_mps = v_max_fts * FT_TO_M if v_max_fts is not None else None
    rev_ratio = _val("reverse")
    rev_fts = _val("reverse", "real") if rev_ratio is not None else None
    rev_mps = rev_fts * FT_TO_M if rev_fts is not None else None
    deadband = _val("deadband")

    sp_dir = res.get("speeds_direct") or {"fwd": {}, "rev": {}}
    fwd_fts = {k: round(v, 3) for k, v in sp_dir.get("fwd", {}).items()}
    fwd_mps = {k: round(v * FT_TO_M, 3) for k, v in sp_dir.get("fwd", {}).items()}
    rev_dir_fts = {k: round(v, 3) for k, v in sp_dir.get("rev", {}).items()}
    rev_dir_mps = {k: round(v * FT_TO_M, 3) for k, v in sp_dir.get("rev", {}).items()}

    yaw_gain_ratio = _val("yaw_gain")
    yaw_rate_max_rps = yaw_gain_ratio * YAW_RATE_MAX if yaw_gain_ratio is not None else None
    yaw_rate_max_dps = yaw_rate_max_rps * RAD_TO_DEG if yaw_rate_max_rps is not None else None
    yaw_cap_ratio = _val("yaw")
    yaw_cap_rps = yaw_cap_ratio * YAW_RATE_MAX if yaw_cap_ratio is not None else None
    yaw_cap_dps = yaw_cap_rps * RAD_TO_DEG if yaw_cap_rps is not None else None
    alpha_ratio = _val("alpha")
    alpha_rps2 = alpha_ratio * ALPHA_MAX_RPS2 if alpha_ratio is not None else None
    alpha_dps2 = alpha_rps2 * RAD_TO_DEG if alpha_rps2 is not None else None
    lr_asym = _val("spin_left_right")
    spin_dir = res.get("spin_rates_direct") or {"ccw": {}, "cw": {}}
    ccw_rps = {k: round(v, 3) for k, v in spin_dir.get("ccw", {}).items()}
    ccw_dps = {k: round(v * RAD_TO_DEG, 1) for k, v in spin_dir.get("ccw", {}).items()}
    cw_rps = {k: round(v, 3) for k, v in spin_dir.get("cw", {}).items()}
    cw_dps = {k: round(v * RAD_TO_DEG, 1) for k, v in spin_dir.get("cw", {}).items()}

    a_model = dyn["model_a_max_fts2"] if dyn else None
    a_cam = dyn["cam_a_peak_max_fts2"] if dyn else None
    a_imu = dyn["imu_a_peak_max_fts2"] if dyn else None
    a_brk_model = dyn["model_a_brake_fts2"] if dyn else None
    a_brk_cam = dyn["cam_a_brake_fts2"] if dyn else None
    a_brk_imu = dyn["imu_a_brake_fts2"] if dyn else None
    tau_s = _val("tau")
    t90_model = dyn["model_t_rise_90_s"] if dyn else None
    t90_cam = dyn["cam_t_rise_90_s"] if dyn else None
    grip_ratio = _val("grip")
    grip_fts2 = grip_ratio * A_LONG_MAX_FT if grip_ratio is not None else None

    act_lag = _val("act_lag")
    obs_lag = _val("obs_lag")
    total_lag = _val("delay_total")
    lag_plus_tau = _val("lag_plus_tau")

    pull_ratio = _val("pull")
    pull_rps = _val("pull", "real")
    bleed_ratio = _val("bleed")
    slip_rad = _val("side_slip")

    # Recommended saw_policy.yaml parameters (STRICTLY parameters declared in saw_policy.py;
    # v_max_ft and yaw_trim_kp are NOT ROS parameters of saw_policy_node and are omitted here).
    latency_patch = round(total_lag, 3) if total_lag is not None else 0.15
    if act_lag is not None:
        cmd_lat_patch = round(act_lag, 3)
    elif total_lag is not None:
        cmd_lat_patch = round(0.45 * total_lag, 3)
    else:
        cmd_lat_patch = 0.07
    cmd_lat_patch = min(cmd_lat_patch, latency_patch)

    arena_ft = run.meta.get("arena_ft")
    non_bb = bool(
        isinstance(arena_ft, (list, tuple))
        and len(arena_ft) >= 2
        and (abs(float(arena_ft[0]) - 48.0) > 0.5 or abs(float(arena_ft[1]) - 48.0) > 0.5)
    )
    patch = dict(
        half_track_ft=round(run.half_track, 3),
        latency_s=latency_patch,
        cmd_latency_s=cmd_lat_patch,
    )
    # NEVER emit sign flips (gyro_sign / y_down) when treads are swapped (turn itself is reversed)!
    if not align["treads_swapped_suspect"]:
        patch["gyro_sign"] = float(align["gyro_sign_recommended"])
        patch["y_down"] = bool(align["y_down_recommended"])
    if non_bb:
        patch["arena_width_ft"] = float(arena_ft[0])
        patch["arena_height_ft"] = float(arena_ft[1])

    outside = [n for n, r in table.items() if r["inside"] is False]
    kinds = {k: sum(s.kind == k for s in segs) for k in ("still", "throttle", "spin", "arc", "free")}

    return dict(
        run=run.name,
        source=run.source,
        imu=run.has_imu,
        imu_hz=round(run.imu_hz, 1) if np.isfinite(run.imu_hz) else None,
        camera_hz=round(run.cam_hz, 1) if np.isfinite(run.cam_hz) else None,
        maneuvers_count=len(segs),
        maneuver_kinds=kinds,
        linear_speed=dict(
            v_max_fts=round(v_max_fts, 3) if v_max_fts is not None else None,
            v_max_mps=round(v_max_mps, 3) if v_max_mps is not None else None,
            v_max_ratio=round(v_max_ratio, 4) if v_max_ratio is not None else None,
            v_max_sigma_fts=round(_val("v_max", "real_sigma"), 3) if _val("v_max", "real_sigma") is not None else None,
            v_max_quality=_val("v_max", "quality"),
            reverse_ratio=round(rev_ratio, 4) if rev_ratio is not None else None,
            reverse_max_fts=round(rev_fts, 3) if rev_fts is not None else None,
            reverse_max_mps=round(rev_mps, 3) if rev_mps is not None else None,
            deadband=round(deadband, 4) if deadband is not None else None,
            per_level_fwd_fts=fwd_fts,
            per_level_fwd_mps=fwd_mps,
            per_level_rev_fts=rev_dir_fts,
            per_level_rev_mps=rev_dir_mps,
        ),
        linear_acceleration=dict(
            a_max_model_fts2=round(a_model, 2) if a_model is not None else None,
            a_max_model_mps2=round(a_model * FT_TO_M, 2) if a_model is not None else None,
            a_max_model_g=round(a_model / G_FT, 2) if a_model is not None else None,
            obs_top_throttle=dyn["obs_top_throttle"] if dyn else None,
            a_max_cam_fts2=round(a_cam, 2) if a_cam is not None else None,
            a_max_cam_mps2=round(a_cam * FT_TO_M, 2) if a_cam is not None else None,
            a_max_imu_fts2=round(a_imu, 2) if a_imu is not None else None,
            a_max_imu_mps2=round(a_imu * FT_TO_M, 2) if a_imu is not None else None,
            imu_cam_accel_ratio=round(dyn["imu_cam_ratio"], 2) if (dyn and dyn.get("imu_cam_ratio")) else None,
            tau_s=round(tau_s, 4) if tau_s is not None else None,
            tau_sigma_s=round(_val("tau", "sigma"), 4) if _val("tau", "sigma") is not None else None,
            t_rise_90_model_s=round(t90_model, 3) if t90_model is not None else None,
            t_rise_90_cam_s=round(t90_cam, 3) if t90_cam is not None else None,
            a_brake_model_fts2=round(a_brk_model, 2) if a_brk_model is not None else None,
            a_brake_cam_fts2=round(a_brk_cam, 2) if a_brk_cam is not None else None,
            a_brake_cam_mps2=round(a_brk_cam * FT_TO_M, 2) if a_brk_cam is not None else None,
            a_brake_imu_fts2=round(a_brk_imu, 2) if a_brk_imu is not None else None,
            grip_fts2=round(grip_fts2, 2) if grip_fts2 is not None else None,
            grip_g=round(grip_fts2 / G_FT, 2) if grip_fts2 is not None else None,
            grip_quality=_val("grip", "quality"),
            per_step=dyn["per_step"] if dyn else [],
        ),
        turn_rate=dict(
            yaw_rate_max_rps=round(yaw_rate_max_rps, 3) if yaw_rate_max_rps is not None else None,
            yaw_rate_max_dps=round(yaw_rate_max_dps, 1) if yaw_rate_max_dps is not None else None,
            yaw_gain_ratio=round(yaw_gain_ratio, 4) if yaw_gain_ratio is not None else None,
            yaw_gain_quality=_val("yaw_gain", "quality"),
            yaw_cap_rps=round(yaw_cap_rps, 3) if yaw_cap_rps is not None else None,
            yaw_cap_dps=round(yaw_cap_dps, 1) if yaw_cap_dps is not None else None,
            yaw_cap_quality=_val("yaw", "quality"),
            alpha_rps2=round(alpha_rps2, 2) if alpha_rps2 is not None else None,
            alpha_dps2=round(alpha_dps2, 1) if alpha_dps2 is not None else None,
            alpha_ratio=round(alpha_ratio, 4) if alpha_ratio is not None else None,
            alpha_quality=_val("alpha", "quality"),
            left_right_asymmetry_pct=round(lr_asym * 100.0, 1) if lr_asym is not None else None,
            per_level_ccw_rps=ccw_rps,
            per_level_ccw_dps=ccw_dps,
            per_level_cw_rps=cw_rps,
            per_level_cw_dps=cw_dps,
        ),
        latency=dict(
            act_lag_s=round(act_lag, 4) if act_lag is not None else None,
            act_lag_quality=_val("act_lag", "quality"),
            obs_lag_s=round(obs_lag, 4) if obs_lag is not None else None,
            obs_lag_quality=_val("obs_lag", "quality"),
            total_lag_s=round(total_lag, 4) if total_lag is not None else None,
            total_lag_quality=_val("delay_total", "quality"),
            lag_plus_tau_s=round(lag_plus_tau, 4) if lag_plus_tau is not None else None,
            imu_acc_act_lag_s=round(dyn["imu_acc_act_lag_s"], 4) if (dyn and dyn.get("imu_acc_act_lag_s") is not None) else None,
        ),
        coupling=dict(
            pull_rps=round(pull_rps, 4) if pull_rps is not None else None,
            pull_ratio=round(pull_ratio, 4) if pull_ratio is not None else None,
            bleed_ratio=round(bleed_ratio, 4) if bleed_ratio is not None else None,
            grip_ratio=round(grip_ratio, 4) if grip_ratio is not None else None,
            side_slip_rad=round(slip_rad, 4) if slip_rad is not None else None,
            side_slip_deg=round(slip_rad * RAD_TO_DEG, 1) if slip_rad is not None else None,
        ),
        alignment_checks=align,
        training_range_check=dict(
            outside_params=outside,
            all_inside=len(outside) == 0,
            parameters={k: dict(measured=r["measured"], trains_over=r["trains_over"], inside=r["inside"],
                                verdict=r["verdict"], suggest=r["suggest"]) for k, r in table.items()},
        ),
        saw_policy_patch=patch,
        replay_overall=overall,
        warnings=warnings,
    )


def format_saw_policy_patch(summary):
    """Render ready-to-paste saw_policy.yaml parameter block (only valid saw_policy.py ROS params)."""
    p = summary["saw_policy_patch"]
    ls = summary["linear_speed"]
    lat = summary["latency"]
    al = summary["alignment_checks"]
    lines = [
        f"# Generated by SIM2REAL/analyze.py from run: {summary['run']}",
        "# Paste these measured values into nemesis_policy_engine/config/saw_policy.yaml",
    ]
    if ls["v_max_fts"] is not None:
        lines.append(
            f"# Reference only (for auton_training/config.py, NOT a saw_policy.yaml param): "
            f"measured top speed = {ls['v_max_fts']:.2f} ft/s ({ls['v_max_mps']:.2f} m/s)"
        )
    if al.get("treads_swapped_suspect"):
        lines += [
            "# WARNING: SWAPPED TREADS / REVERSED TURN DETECTED!",
            "# Fix nemesis_control/tread_calibration.json (or swap L/R treads / reverse steering channel).",
            "# Do NOT flip gyro_sign or y_down in saw_policy.yaml!",
        ]
    lines += [
        "/**:",
        "  ros__parameters:",
        f"    half_track_ft: {p['half_track_ft']:.3f}",
        f"    latency_s: {p['latency_s']:.3f}          # total cmd -> camera loop lag ({lat['total_lag_quality']})",
        f"    cmd_latency_s: {p['cmd_latency_s']:.3f}      # cmd -> actuator lag ({lat['act_lag_quality']})",
    ]
    if "gyro_sign" in p:
        lines.append(f"    gyro_sign: {p['gyro_sign']:+.1f}           # check: {al['gyro_sign_status']} ({al['gyro_votes']} votes)")
    if "y_down" in p:
        lines.append(f"    y_down: {'true' if p['y_down'] else 'false'}            # check: {al['y_down_status']} ({al['cam_arc_votes']} arc votes)")
    if "arena_width_ft" in p:
        lines.append(f"    arena_width_ft: {p['arena_width_ft']:.1f}     # test floor size from this run (0.0 for BattleBox)")
        lines.append(f"    arena_height_ft: {p['arena_height_ft']:.1f}")
    return "\n".join(lines) + "\n"


def print_executive_summary(summary, patch_text, say=print):
    """Print a crisp executive summary table to stdout."""
    f = lambda v, fmt=".2f", na="n/a": na if v is None else format(v, fmt)
    ls = summary["linear_speed"]
    la = summary["linear_acceleration"]
    tr = summary["turn_rate"]
    lat = summary["latency"]
    cp = summary["coupling"]
    al = summary["alignment_checks"]
    rc = summary["training_range_check"]
    bar = "=" * 78

    say(f"\n{bar}")
    say(f"SIM2REAL CALIBRATION SUMMARY — {summary['run']}")
    say(f"Sensors: camera {f(summary['camera_hz'], '.1f')} Hz | "
        f"IMU {'ON @ ' + f(summary['imu_hz'], '.1f') + ' Hz' if summary['imu'] else 'OFF'} | "
        f"maneuvers: {summary['maneuvers_count']} {summary['maneuver_kinds']}")
    say(bar)

    say("1. LINEAR SPEED & MAX SPEED")
    say(f"   Max speed (v_max)    : {f(ls['v_max_fts'])} ft/s  ({f(ls['v_max_mps'])} m/s)  "
        f"[sim share {f(ls['v_max_ratio'], '.3f')}, {ls['v_max_quality']}]")
    say(f"   Reverse max speed    : {f(ls['reverse_max_fts'])} ft/s  ({f(ls['reverse_max_mps'])} m/s)  "
        f"[reverse ratio {f(ls['reverse_ratio'], '.3f')}]")
    say(f"   Throttle deadband    : {f(ls['deadband'], '.3f')} share of full throttle")
    if ls["per_level_fwd_fts"] or ls["per_level_rev_fts"]:
        fwd_s = ", ".join(f"{k}: {v:.2f} ft/s ({v * FT_TO_M:.2f} m/s)" for k, v in ls["per_level_fwd_fts"].items())
        rev_s = ", ".join(f"{k}: {v:.2f} ft/s ({v * FT_TO_M:.2f} m/s)" for k, v in ls["per_level_rev_fts"].items())
        if fwd_s:
            say(f"   Steady fwd by level  : {fwd_s}")
        if rev_s:
            say(f"   Steady rev by level  : {rev_s}")

    say("\n2. LINEAR ACCELERATION & RESPONSE")
    say(f"   Peak accel (1.0 thr) : {f(la['a_max_model_fts2'], '.1f')} ft/s^2  ({f(la['a_max_model_mps2'], '.2f')} m/s^2, "
        f"{f(la['a_max_model_g'], '.2f')} g)  [fitted plant]")
    thr_tag = f"@{la['obs_top_throttle']:.2f}" if la.get("obs_top_throttle") is not None else "obs"
    say(f"   Peak accel ({thr_tag:<5s})   : camera {f(la['a_max_cam_fts2'], '.1f')} ft/s^2 ({f(la['a_max_cam_mps2'], '.2f')} m/s^2) | "
        f"IMU {f(la['a_max_imu_fts2'], '.1f')} ft/s^2 ({f(la['a_max_imu_mps2'], '.2f')} m/s^2)"
        + (f"  [IMU/cam ratio {la['imu_cam_accel_ratio']:.2f}]" if la["imu_cam_accel_ratio"] is not None else ""))
    say(f"   Time constant (tau)  : {f(la['tau_s'], '.3f')} s  |  0->90% rise: model {f(la['t_rise_90_model_s'], '.3f')} s, "
        f"cam {f(la['t_rise_90_cam_s'], '.3f')} s")
    say(f"   Braking decel ({thr_tag:<5s}): camera {f(la['a_brake_cam_fts2'], '.1f')} ft/s^2 ({f(la['a_brake_cam_mps2'], '.2f')} m/s^2) | "
        f"IMU {f(la['a_brake_imu_fts2'], '.1f')} ft/s^2 | 1.0 model {f(la['a_brake_model_fts2'], '.1f')} ft/s^2")
    say(f"   Traction limit (grip): {f(la['grip_fts2'], '.1f')} ft/s^2 ({f(la['grip_g'], '.2f')} g) [{la['grip_quality']}]")

    say("\n3. TURN RATE & ANGULAR ACCELERATION")
    say(f"   Max turn (yaw_gain)  : {f(tr['yaw_rate_max_rps'])} rad/s  ({f(tr['yaw_rate_max_dps'], '.1f')} deg/s)  "
        f"[sim share {f(tr['yaw_gain_ratio'], '.3f')}, {tr['yaw_gain_quality']}]")
    say(f"   Yaw cap              : {f(tr['yaw_cap_rps'])} rad/s  ({f(tr['yaw_cap_dps'], '.1f')} deg/s)  [{tr['yaw_cap_quality']}]")
    say(f"   Angular accel (alpha): {f(tr['alpha_rps2'], '.1f')} rad/s^2 ({f(tr['alpha_dps2'], '.0f')} deg/s^2)  "
        f"[sim share {f(tr['alpha_ratio'], '.3f')}, {tr['alpha_quality']}]")
    say(f"   L/R spin asymmetry   : {f(tr['left_right_asymmetry_pct'], '+.1f')}%")
    if tr["per_level_ccw_rps"] or tr["per_level_cw_rps"]:
        ccw_s = ", ".join(f"{k}: {v:+.2f} rad/s ({v * RAD_TO_DEG:+.0f} deg/s)" for k, v in tr["per_level_ccw_rps"].items())
        cw_s = ", ".join(f"{k}: {v:+.2f} rad/s ({v * RAD_TO_DEG:+.0f} deg/s)" for k, v in tr["per_level_cw_rps"].items())
        if ccw_s:
            say(f"   Steady CCW (left)    : {ccw_s}")
        if cw_s:
            say(f"   Steady CW  (right)   : {cw_s}")

    say("\n4. LATENCY")
    say(f"   Actuator lag (act)   : {f(lat['act_lag_s'], '.3f')} s  [{lat['act_lag_quality']}]"
        + (f"  (IMU accel onset check: {lat['imu_acc_act_lag_s']:.3f} s)" if lat["imu_acc_act_lag_s"] is not None else ""))
    say(f"   Camera lag   (obs)   : {f(lat['obs_lag_s'], '.3f')} s  [{lat['obs_lag_quality']}]")
    say(f"   Total loop latency   : {f(lat['total_lag_s'], '.3f')} s  [{lat['total_lag_quality']}]  |  lag + tau: {f(lat['lag_plus_tau_s'], '.3f')} s")

    say("\n5. COUPLING & ALIGNMENT CHECKS")
    if al.get("treads_swapped_suspect"):
        say("   [WARNING] SWAPPED TREADS / REVERSED TURN DETECTED — fix tread_calibration.json / swap treads;")
        say("             do NOT flip gyro_sign or y_down in saw_policy.yaml!")
    say(f"   gyro_sign check      : [{al['gyro_sign_status']}] -> recommended gyro_sign: {al['gyro_sign_recommended']:+.1f} "
        f"(votes {al['gyro_votes']}, quat/gyro match: {al['gyro_quat_consistent']})")
    say(f"   y_down / frame check : [{al['y_down_status']}] -> recommended y_down: {'true' if al['y_down_recommended'] else 'false'} "
        f"(arc votes {al['cam_arc_votes']}, cam/IMU match: {al['cam_vs_imu_votes']})")
    if al["accel_z_median_mps2"] is not None:
        say(f"   IMU gravity (accel_z): {al['accel_z_median_mps2']:+.2f} m/s^2")
    say(f"   Alignment diagnosis  : {al['diagnosis']}")
    say(f"   Pull / Bleed / Slip  : pull {f(cp['pull_rps'], '+.3f')} rad/s ({f(cp['pull_ratio'], '+.3f')}) | "
        f"bleed {f(cp['bleed_ratio'], '.3f')} | side_slip {f(cp['side_slip_deg'], '+.1f')} deg")

    say("\n6. AUTON_TRAINING / CONFIG.PY (SAW_DR) RANGE CHECK")
    if rc["outside_params"]:
        say(f"   [ALERT] OUTSIDE RL TRAINING DOMAIN: {', '.join(rc['outside_params'])}")
        for name in rc["outside_params"]:
            r = rc["parameters"][name]
            say(f"     - {name:<16s}: measured {f(r['measured'], '.3f')} vs trains_over [{r['trains_over'][0]:g}, {r['trains_over'][1]:g}] "
                f"({r['verdict']}) -> suggest [{r['suggest'][0]:g}, {r['suggest'][1]:g}]")
    else:
        say("   [PASS] All measured parameters fall inside auton_training/config.py SAW_DR ranges.")

    say("\n7. READY-TO-PASTE saw_policy.yaml BLOCK (also saved to saw_policy_patch.yaml)")
    for line in patch_text.strip().splitlines():
        say("   " + line)
    say(bar + "\n")


def analyze(run_dir, use_imu=True, numbers=None, say=print, print_summary=True):
    """Analyse one run folder and write fit.json, summary.json, saw_policy_patch.yaml,
    replay.csv, replay.png and report.md into it. Returns the contents of fit.json."""
    run = load_run(run_dir, use_imu)
    segs = find_segments(run)
    kinds = {k: sum(s.kind == k for s in segs) for k in ("still", "throttle", "spin", "arc", "free")}
    imu_str = f"yes ({run.imu_hz:.1f} Hz)" if (run.has_imu and np.isfinite(run.imu_hz)) else ("yes" if run.has_imu else "no")
    say(f"{run.name}: {len(segs)} maneuvers {kinds}, IMU {imu_str}")
    prior = dict(NOMINAL)
    if numbers:
        earlier = json.loads(Path(numbers).read_text())
        prior.update({k: v for k, v in earlier["plant"].items() if k in NOMINAL})
        prior.update({k: earlier["delays"][k] for k in ("d_cam", "d_imu")})
    res, num, noise, dyn, align, warnings = fit_run(run, segs, prior, say)
    for w in warnings:
        say("  WARNING: " + w)
    both_replays(run, segs, num)
    track, off, wander = start_headings(run, segs, num)
    extras = []
    if run.has_imu:
        extras.append(f"IMU yaw against the arena frame: offset {off:+.3f} rad" +
                      (f", wandering {wander:.3f} rad between maneuvers." if wander is not None else "."))
        slip = side_slip(run, segs, num, track, noise["pos"] if np.isfinite(noise["pos"]) else 0.2)
        if slip:
            angle, sd, accel, where = slip
            seen = abs(angle) > max(0.15, 3 * sd)
            res["side_slip"] = entry(angle, sd, "measured" if seen else "weak", unit="rad",
                                     how=f"sideways over forward travel in the arc '{where}' (camera travel against IMU heading)",
                                     note=(f"At {accel:.0f} ft/s^2 of sideways acceleration ({accel / 32.174:.2f} g). " +
                                           ("The robot slides in its arcs." if seen else "No slip shown: this is within what "
                                            "camera noise, the heading offset and the two delays can fake.")))
    rows, summary_per_m = replay(run, segs, num)
    drive = [m for m in summary_per_m if m["kind"] != "still"] or summary_per_m
    if drive:
        w = np.array([max(m["seconds"], 0.01) for m in drive])
        overall = {k: float(np.average([m[k] for m in drive], weights=w)) if "typical" in k else float(max(m[k] for m in drive))
                   for k in ("fit_typical_ft", "fit_worst_ft", "nominal_typical_ft", "nominal_worst_ft")}
    else:
        overall = {k: None for k in ("fit_typical_ft", "fit_worst_ft", "nominal_typical_ft", "nominal_worst_ft")}
    table = simulator_table(res)
    summary_obj = build_summary(run, res, num, dyn, align, table, overall, noise, segs, warnings)
    patch_text = format_saw_policy_patch(summary_obj)

    fit = dict(run=run.name, source=run.source, imu=run.has_imu, analysed=time.strftime("%Y-%m-%d %H:%M:%S"),
               numbers=res, plant={k: float(num[k]) for k in NOMINAL}, delays=dict(d_cam=num["d_cam"], d_imu=num["d_imu"]),
               linear_dynamics=dyn, alignment=align, saw_policy_patch=summary_obj["saw_policy_patch"],
               simulator=table, replay=dict(overall=overall, per_maneuver=summary_per_m), warnings=warnings,
               truth=run.meta.get("truth"))
    d = run.dir
    (d / "fit.json").write_text(json.dumps(fit, indent=2))
    (d / "summary.json").write_text(json.dumps(summary_obj, indent=2) + "\n")
    (d / "saw_policy_patch.yaml").write_text(patch_text)
    with open(d / "replay.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["t", "maneuver", "kind", "x_ft", "y_ft", "heading_imu_rad", "x_fit", "y_fit", "heading_fit", "err_fit_ft",
                     "x_nominal", "y_nominal", "heading_nominal", "err_nominal_ft"])
        wr.writerows([[f"{v:.4f}" if isinstance(v, float) else v for v in r] for r in rows])
    draw(run, segs, noise, d / "replay.png")
    extras.append(f"Alignment check: {align['diagnosis']}")
    write_report(run, res, table, summary_per_m, overall, noise, extras, warnings, d / "report.md")
    if overall["fit_typical_ft"] is not None and np.isfinite(overall["fit_typical_ft"]):
        say(f"  replay: fitted typically {overall['fit_typical_ft']:.2f} ft off (worst {overall['fit_worst_ft']:.2f}), "
            f"nominal {overall['nominal_typical_ft']:.2f} ft (worst {overall['nominal_worst_ft']:.2f})")
    if run.source == "robot":
        queue_files("sim2real", d, [d / name for name in (
            "fit.json", "summary.json", "saw_policy_patch.yaml", "replay.csv", "replay.png", "report.md",
        )])
    say(f"  wrote fit.json, summary.json, saw_policy_patch.yaml, replay.csv, replay.png, report.md in {d}")
    if print_summary:
        print_executive_summary(summary_obj, patch_text, say=say)
    return fit


# ─── Self-test: a made-up run with known numbers ──────────────────────────

COASTING_P = 0.02    # share of the made-up camera frames in which the tracker is coasting


def test_drives():
    """A session like the README's, named like maneuvers.py names its own:
    (maneuver, detail, [(seconds, throttle, turn), ...])."""
    lead, out = (0.3, 0.0, 0.0), (1.0, 0.0, 0.0)
    drives = [("still", "nothing for 2 s", [(2.0, 0.0, 0.0)])]
    for lvl in (0.3, 0.6, 1.0):
        hold = min(1.5, 24.0 / (lvl * 22.0))
        drives += [(f"step_{way}_{lvl}", f"throttle {s * lvl:+.1f} for {hold:.2f} s", [lead, (hold, s * lvl, 0.0), out])
                   for way, s in (("fwd", 1), ("rev", -1))]
    for lvl in (0.3, 0.6, 1.0):
        drives += [(f"spin_{way}_{lvl}", f"turn {s * lvl:+.1f} for 1.5 s", [lead, (1.5, 0.0, s * lvl), out])
                   for way, s in (("ccw", 1), ("cw", -1))]
    drives += [(f"arc_{n}", f"throttle {a:+.1f} turn {b:+.2f} for 2 s", [lead, (2.0, a, b), out])
               for n, (a, b) in enumerate(((0.5, 0.4), (0.5, -0.4), (0.8, 0.25), (-0.5, 0.4)), 1)]
    drives += [("straight_fwd", "throttle +0.5 for 2 s", [lead, (2.0, 0.5, 0.0), out]),
               ("doublet", "throttle +0.6 then -0.6 for 0.6 s each", [lead, (0.6, 0.6, 0.0), (0.6, -0.6, 0.0), out])]
    return drives


def make_run(folder, truth, seed):
    """Write a run folder (README format) for a robot with the numbers in
    `truth`, straight from plant.simulate: delayed commands, a noisy, late
    camera that drops frames and sometimes coasts, a noisy IMU whose yaw has
    its own zero."""
    rng = np.random.default_rng(seed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    numbers = {k: truth[k] for k in NOMINAL}
    k = plant.tread_k(truth["half_track_ft"])
    t0 = 1.7e9
    cmd, events, cam, imu = [], [], [], []
    clock, yaw_zero = 2.0, rng.uniform(-math.pi, math.pi)
    drives = test_drives()
    for n, (name, detail, parts) in enumerate(drives):
        # commands every 0.03 s (with a little jitter), then the robot's true motion from the delayed commands
        tc, thr, trn = [], [], []
        t = clock
        for seconds, a, b in parts:
            for _ in range(int(round(seconds / 0.03))):
                tc.append(t + rng.uniform(-0.001, 0.001)); thr.append(a); trn.append(b)
                t += 0.03
        tc = np.array(tc)
        left, right = plant.mix(np.array(thr), np.array(trn), k)
        end = tc[-1]
        heading = rng.uniform(-math.pi, math.pi)
        start = (24.0 + rng.uniform(-6, 6), 24.0 + rng.uniform(-6, 6), heading)
        t_cam = np.arange(clock - 1.9, end + 2.2, 1 / 30.0)
        t_cam = t_cam + rng.uniform(-0.002, 0.002, len(t_cam))
        t_imu = np.arange(clock - 1.9, end + 2.2, 0.01)
        true_cam = plant.simulate(tc + truth["act_lag"], left, right, start, t_out=t_cam, **numbers)
        true_imu = plant.simulate(tc + truth["act_lag"], left, right, start, t_out=t_imu, **numbers)
        cmd += [(t0 + a, l, r, -1.0, 0.0) for a, l, r in zip(tc, left, right)]
        events += [(t0 + tc[0], "maneuver_start", name, detail), (t0 + end, "maneuver_end", name, detail),
                   (t0 + end + 1.8, "override_on", "", ""), (t0 + end + 2.6, "override_off", "", "")]
        last = None
        for i, tt in enumerate(t_cam):
            if rng.random() < truth["dropout"]:
                continue
            arrive = tt + truth["obs_lag"] + rng.uniform(-0.002, 0.002)
            x = true_cam["x_ft"][i] + rng.normal(0, truth["pos_noise"])
            y = true_cam["y_ft"][i] + rng.normal(0, truth["pos_noise"])
            coasting = last is not None and rng.random() < truth["coasting"]
            if coasting:
                x, y = last[0] + rng.normal(0, 1.0), last[1] + rng.normal(0, 1.0)
            last = (x, y)
            cam.append((t0 + arrive, t0 + arrive - 0.001, x, y, int(coasting)))
        accel = np.gradient(true_imu["v_fts"], t_imu) * 0.3048
        for i, tt in enumerate(t_imu):
            imu.append((t0 + tt + truth["imu_lag"], t0 + tt + truth["imu_lag"] - 0.001,
                        true_imu["heading_rad"][i] + yaw_zero + 0.002 * tt + rng.normal(0, truth["hdg_noise"]),
                        true_imu["omega_rps"][i] + truth["gyro_bias"] + rng.normal(0, truth["gyro_noise"]),
                        accel[i] + rng.normal(0, 0.3),
                        true_imu["v_fts"][i] * true_imu["omega_rps"][i] * 0.3048 + rng.normal(0, 0.3),
                        9.80665 + rng.normal(0, 0.05)))
        clock = end + 4.5

    def write(name, header, rows):
        with open(folder / name, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)
    write("commands.csv", ["t", "left", "right", "blade", "arm"], cmd)
    write("events.csv", ["t", "event", "maneuver", "detail"], events)
    write("position.csv", ["t", "t_stamp", "x_ft", "y_ft", "coasting"], sorted(cam))
    write("opponent.csv", ["t", "t_stamp", "x_ft", "y_ft", "coasting"], [])
    write("imu.csv", ["t", "t_stamp", "yaw_rad", "gyro_z", "accel_x", "accel_y", "accel_z"], imu)
    (folder / "meta.json").write_text(json.dumps(dict(
        name=folder.name, started=t0, source="fake", arena_ft=[48, 48],
        maneuvers=[dict(name=a, detail=b) for a, b, _ in drives],
        mixer=dict(half_track_ft=truth["half_track_ft"], tread_k=k), limits={}, truth=truth), indent=2))


def draw_truth(seed):
    """A robot away from nominal: every number drawn from the range the
    simulator trains over, with delays and sensor noise to match."""
    rng = np.random.default_rng(1000 + seed)
    truth = {k: float(rng.uniform(*TRAINS_OVER[k])) for k in PLANT_KEYS + ["act_lag", "obs_lag"]}
    truth.update(half_track_ft=NOMINAL["half_track_ft"], imu_lag=0.010, pos_noise=float(rng.uniform(0.1, 0.3)),
                 dropout=float(rng.uniform(0.02, 0.08)), coasting=COASTING_P, gyro_noise=0.05,
                 gyro_bias=float(rng.uniform(-0.02, 0.02)), hdg_noise=0.01)
    return truth


def compare(truth, fits):
    """Print truth against fitted, one column per analysis. Returns the rows."""
    want = dict(truth)
    want.update(delay_total=truth["act_lag"] + truth["obs_lag"], delay_imu=truth["act_lag"] + truth.get("imu_lag", 0.0),
                lag_plus_tau=truth["act_lag"] + truth["obs_lag"] + truth["tau"],
                dropout=1 - (1 - truth["dropout"]) * (1 - truth.get("coasting", 0.0)))
    # What the path alone decides when the yaw cap is unknown: these two products
    want["pull x yaw"], want["bleed / yaw"] = truth["pull"] * truth["yaw"], truth["bleed"] / truth["yaw"]
    names = [n for n in PLANT_KEYS + ["pull x yaw", "bleed / yaw", "delay_total", "lag_plus_tau", "delay_imu", "act_lag",
                                      "obs_lag", "pos_noise", "dropout", "gyro_noise", "hdg_noise"] if n in want]
    head = f"{'number':<13}{'truth':>8}  " + "  ".join(f"{label:<36}" for label in fits)
    print(head + "\n" + "-" * len(head))
    rows = []
    for name in names:
        line = f"{name:<13}{want[name]:>8.3f}  "
        for label, fit in fits.items():
            e, pl = fit["numbers"].get(name), fit["plant"]
            if " " in name:
                pull_bleed = fit["numbers"]["pull" if "pull" in name else "bleed"]["value"] is not None
                e = dict(value=pl["pull"] * pl["yaw"] if "pull" in name else pl["bleed"] / pl["yaw"], sigma=None,
                         quality="measured") if pull_bleed else None
            if not e or e["value"] is None:
                cell = "not measured"
            else:
                mark = {"bound": ">=" if name != "act_lag" else "<=", "weak": "~ "}.get(e["quality"], "  ")
                pm = f"+-{e['sigma']:6.3f}" if e["sigma"] is not None else " " * 8
                cell = f"{mark}{e['value']:7.3f} {pm}  err {e['value'] - want[name]:+7.3f}"
                rows.append((name, label, want[name], e["value"], e["sigma"], e["quality"]))
            line += f"{cell:<36}  "
        print(line)
    for label, fit in fits.items():
        o = fit["replay"]["overall"]
        print(f"replay, {label}: fitted {o['fit_typical_ft']:.2f} ft typical / {o['fit_worst_ft']:.2f} worst; "
              f"nominal {o['nominal_typical_ft']:.2f} / {o['nominal_worst_ft']:.2f}")
    return rows


def selftest(seeds, keep=None):
    """For each seed: make a run with hidden numbers, fit it with and without
    its IMU, and print truth against fitted."""
    rows = []
    for seed in seeds:
        truth = draw_truth(seed)
        base = Path(keep) if keep else Path(tempfile.mkdtemp(prefix="sim2real_selftest_"))
        folder = base / f"selftest_{seed}"
        make_run(folder, truth, seed)
        bare = base / f"selftest_{seed}_no_imu"
        shutil.copytree(folder, bare, dirs_exist_ok=True)
        (bare / "imu.csv").write_text("t,t_stamp,yaw_rad,gyro_z,accel_x,accel_y,accel_z\n")
        print(f"\n=== selftest seed {seed}: camera noise {truth['pos_noise']:.2f} ft, {truth['dropout'] * 100:.0f}% of frames dropped ===")
        started = time.time()
        fits = {"with IMU": analyze(folder, print_summary=False),
                "no IMU (path only)": analyze(bare, print_summary=False)}
        print(f"  ({time.time() - started:.0f} s)\n")
        rows += [(seed,) + r for r in compare(truth, fits)]
        if not keep:
            shutil.rmtree(base)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir", nargs="?", help="a run folder (SIM2REAL/runs/<name>)")
    ap.add_argument("--no-imu", action="store_true", help="ignore imu.csv")
    ap.add_argument("--numbers", help="fit.json of an earlier run: numbers this run does not measure start from it")
    ap.add_argument("--selftest", nargs="*", type=int, metavar="SEED", help="fit made-up runs with known numbers (default seeds 1 2 3)")
    ap.add_argument("--keep", help="with --selftest: keep the made-up run folders in this directory")
    args = ap.parse_args()
    if args.selftest is not None:
        selftest(args.selftest or [1, 2, 3], args.keep)
    elif args.run_dir:
        analyze(args.run_dir, use_imu=not args.no_imu, numbers=args.numbers)
    else:
        ap.error("give a run folder or --selftest")


if __name__ == "__main__":
    main()
