#!/usr/bin/env python3
"""
PPM bench test: what the PC's PPM output (nemesis_control/src/sim2real.py) does with a command,
with no transmitter and no robot. It publishes scripted /control/channels events, records the
PPM signal back through the sound card, decodes every frame and measures:

    delay      command published -> first PPM frame that carries it (docs/state_machine.md bug 1)
    failsafe   last command -> sticks back at neutral (0.5 s of silence, plus the delay)
    values     every channel against what was sent (float_to_us), and left/right order
    idle       what goes out before any command, and the blade channel (bug 5)
    NaN        what a NaN command becomes (bug 4: full reverse)
    signal     frame period and broken frames (audio underruns)

Setup. The trainer cable UNPLUGGED from the Zorro, the robot off:

    1. Start only the PPM output (with ROS sourced):
           cd nemesis_control/src && python -u sim2real.py
       (NEMESIS_PPM_WEAPON=true in front to test the blade and arm channels as well.)
       Nothing else may publish /control/channels: no policy, no mux. The script checks.
    2. Bring the PPM signal back into the PC, either
         a. a cable from the headphone output to a line or mic input:  --device <input>
         b. on PipeWire or PulseAudio, the monitor of the output (no DAC or cable in the path):
               PULSE_SOURCE="$(pactl get-default-sink).monitor" python SIM2REAL/ppm_bench.py --bench --device pulse
       python SIM2REAL/ppm_bench.py --list-devices   lists the inputs.
    3. python SIM2REAL/ppm_bench.py --bench
       -> SIM2REAL/runs/<date_time>_ppm_bench/: audio.wav, events.csv, clock.json, frames.csv,
          ppm_report.md and ppm_report.json

    python SIM2REAL/ppm_bench.py --analyse SIM2REAL/runs/<run>   report a saved recording again
    python SIM2REAL/ppm_bench.py --selftest                       decoder and report on made-up signals

All times are on the PC's monotonic clock. The recording's input latency, as the sound driver
reports it, is taken off; a few milliseconds of uncertainty remain.
"""
import argparse
import csv
import json
import math
import sys
import tempfile
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent

# As in nemesis_control/src/sim2real.py and control_listener.py
SAMPLE_HZ = 44100
NUM_CHANNELS = 8
FRAME_US = 22500
PULSE_US = 300
NEUTRAL_US = 1500
BLADE_STOPPED_US = 1000
STALE_SEC = 0.5
LOOP_DT = 0.02                 # sim2real.py's main loop
PUBLISH_DT = 0.03              # as the policy and the test pilot publish

TOL_US = 30                    # one audio sample is 22.7 us, and sim2real.py rounds to whole samples
NAN = float("nan")

# (name, seconds, [left, right, blade, arm] or None = publish nothing)
PLAN = [
    ("idle", 2.0, None),
    ("left +0.5, right -0.5", 1.5, (0.5, -0.5, -1.0, 0.0)),
    ("both 0", 1.5, (0.0, 0.0, -1.0, 0.0)),
    ("left -1, right +1", 1.5, (-1.0, 1.0, -1.0, 0.0)),
    ("left +0.25, right +0.75", 1.5, (0.25, 0.75, -1.0, 0.0)),
    ("silence", 2.5, None),
    ("left +1, right +1", 1.5, (1.0, 1.0, -1.0, 0.0)),
    ("silence", 2.5, None),
    ("blade -0.5, arm +0.5", 1.5, (0.0, 0.0, -0.5, 0.5)),
    ("silence", 2.5, None),
    ("left NaN", 1.5, (NAN, 0.0, -1.0, 0.0)),
    ("silence", 3.0, None),
]

#                       PASS if <=  WARN if <=   (else FAIL)
LIMITS = dict(delay_s=(0.10, 0.30), failsafe_s=(0.65, 0.90), value_us=(TOL_US, TOL_US),
              broken_share=(0.001, 0.01), period_us=(150.0, 400.0))


def float_to_us(v):
    """sim2real.float_to_us, NaN included: max(-1, nan) is -1, so NaN becomes 1000 us."""
    v = min(max(-1.0, float(v)), 1.0)
    return round(500 * v + 1500)


def expected(cmd, weapon):
    """The eight channels sim2real.py should send for a command (None = no fresh command)."""
    ch = [NEUTRAL_US] * NUM_CHANNELS
    if weapon:
        ch[2] = BLADE_STOPPED_US
    if cmd is not None:
        left, right, blade, arm = cmd
        ch[0], ch[1] = float_to_us(left), float_to_us(right)
        if weapon:
            ch[2], ch[3] = float_to_us(blade), float_to_us(arm)
    return np.array(ch, dtype=float)


def ppm_frame(channels_us, fs=SAMPLE_HZ):
    """One frame exactly as sim2real.generate_ppm_frame builds it: +1 = pulse, -1 = gap."""
    per_us = fs / 1e6
    high = round(PULSE_US * per_us)
    parts = []
    for us in channels_us:
        parts += [np.ones(high), -np.ones(round((us - PULSE_US) * per_us))]
    parts += [np.ones(high), -np.ones(round((FRAME_US - sum(channels_us) - PULSE_US) * per_us))]
    return np.concatenate(parts)


# ─── Decoding ─────────────────────────────────────────────────────────────

def decode(x, fs=SAMPLE_HZ):
    """The frames in a recording of the PPM signal: SimpleNamespace(start = sample position of
    each frame's first pulse, ch = (n, 8) channel lengths in us, broken = frames that did not
    decode, polarity). It finds the signal's edges, not its levels, so it works either way up and
    through an AC-coupled input, whose level drifts."""
    out = SimpleNamespace(start=np.zeros(0), ch=np.zeros((0, NUM_CHANNELS)), broken=0, polarity=None,
                          why=None)
    x = np.asarray(x, dtype=float)
    if len(x) < 4 * FRAME_US * fs / 1e6:
        out.why = "recording too short"
        return out
    d = x[2:] - x[:-2]             # over two samples: a whole edge, against the noise of two
    edge = float(np.percentile(np.abs(d), 99.9))
    if edge < 10 * max(float(np.median(np.abs(d))), 1e-6) or edge < 1e-3:
        out.why = "no PPM signal in the recording (silence or noise only)"
        return out
    steep = np.flatnonzero(np.abs(d) > 0.35 * edge)
    sign = np.sign(d[steep])
    cut = np.flatnonzero((np.diff(steep) > 1) | (np.diff(sign) != 0)) + 1
    pos, sg = [], []
    for g in np.split(np.arange(len(steep)), cut):
        i0, i1 = int(steep[g[0]]), int(steep[g[-1]]) + 2
        a, b = x[max(i0 - 1, 0)], x[min(i1 + 1, len(x) - 1)]
        mid = (a + b) / 2
        p = None
        for j in range(max(i0 - 1, 0), min(i1 + 1, len(x) - 1)):   # where it crosses half-way
            if (x[j] - mid) * (x[j + 1] - mid) <= 0 and x[j + 1] != x[j]:
                p = j + (mid - x[j]) / (x[j + 1] - x[j])
                break
        pos.append(p if p is not None else i0 + 0.5)
        sg.append(sign[g[0]])
    pos, sg = np.array(pos), np.array(sg)

    def width(first, second):       # median distance from an edge to the next edge the other way
        a, b = pos[sg == first], pos[sg == second]
        j = np.searchsorted(b, a)
        ok = j < len(b)
        return float(np.median(b[j[ok]] - a[ok])) if ok.any() else math.inf
    want = PULSE_US * fs / 1e6
    w_up, w_down = width(1, -1), width(-1, 1)
    if min(abs(w_up - want), abs(w_down - want)) > 0.5 * want:
        out.why = f"no {PULSE_US} us pulses found: not a PPM signal"
        return out
    out.polarity = "pulses high" if abs(w_up - want) <= abs(w_down - want) else "pulses low (inverted)"
    up = 1 if out.polarity == "pulses high" else -1
    # a pulse: an edge with the opposite edge one pulse width later (a noise spike has no partner)
    starts, ends = pos[sg == up], pos[sg == -up]
    j = np.searchsorted(ends, starts)
    w = np.where(j < len(ends), ends[np.minimum(j, len(ends) - 1)] - starts, np.inf)
    starts = starts[(w > 0.6 * want) & (w < 1.5 * want)]
    iv = np.diff(starts) / fs * 1e6
    sync = np.flatnonzero(iv > 3000)
    frames, chans = [], []
    for j in sync:
        seg = iv[j + 1: j + 1 + NUM_CHANNELS]
        if j + 1 + NUM_CHANNELS >= len(iv):
            break                                   # the recording ends inside this frame
        if iv[j + 1 + NUM_CHANNELS] > 3000 and np.all((seg > 700) & (seg < 2400)):
            frames.append(starts[j + 1])
            chans.append(seg)
        else:
            out.broken += 1
    if frames:
        out.start, out.ch = np.array(frames), np.array(chans)
    else:
        out.why = "pulses found, but no whole frames"
    return out


def clock_offset(n_end, mono, fs, in_latency):
    """Monotonic time of the recording's first sample, from (samples so far, time.monotonic()) at
    each audio callback. A callback comes after its samples were captured, never before, so the
    smallest (time - samples / fs) is the least delayed; the driver's input latency comes off it."""
    return float(np.min(np.asarray(mono, float) - np.asarray(n_end, float) / fs)) - float(in_latency)


# ─── Analysis ─────────────────────────────────────────────────────────────

def analyse_frames(ft, ch, broken, steps, pubs, notes=()):
    """The report as a dict, from frame times (s, monotonic), their channels (us), the steps
    (SimpleNamespace i, name, t, cmd) and the publishes (SimpleNamespace t, step, cmd)."""
    rep = dict(frames=int(len(ft)), broken=int(broken), notes=list(notes), steps=[], delays=[], failsafe=[])
    if len(ft) < 20:
        rep["checks"] = [dict(check="PPM frames decoded", value=len(ft), unit="frames", status="FAIL",
                              limit=">= 20", why="; ".join(notes) or "no PPM frames in the recording")]
        return rep
    first_pub = pubs[0].t if pubs else math.inf
    idle = ch[ft < first_pub]
    idle_ch = np.median(idle, axis=0) if len(idle) else None
    weapon = bool(idle_ch is not None and idle_ch[2] < 1250)
    neutral = expected(None, weapon)
    rep.update(weapon=weapon, idle_us=None if idle_ch is None else [round(float(v)) for v in idle_ch])
    period = np.diff(ft) * 1e6
    rep["period_us"] = float(np.median(period))
    rep["period_spread_us"] = float(np.percentile(period, 99) - np.percentile(period, 1))

    by_step = {}
    for p in pubs:
        by_step.setdefault(p.step, []).append(p)
    prev = idle_ch if idle_ch is not None else neutral
    last_cmd_t, seen_t, delays_so_far = None, None, []
    for st in steps:
        row = dict(step=st.i, name=st.name, command=None if st.cmd is None else
                   [None if math.isnan(v) else v for v in st.cmd])
        ps = by_step.get(st.i, [])
        if st.cmd is not None and ps:
            t1, tl = ps[0].t, ps[-1].t
            exp = expected(st.cmd, weapon)
            row["expected_us"] = [int(v) for v in exp]
            # the delay: the first frame after the first publish that differs from what went before,
            # and comes before the next command was sent (a step that changes nothing has none)
            nxt = min((p.t for p in pubs if p.step > st.i), default=math.inf)
            k = np.flatnonzero((ft >= t1) & (ft < nxt) & (np.abs(ch[:, :4] - prev[:4]).max(axis=1) > TOL_US))
            delay = float(ft[k[0]] - t1) if len(k) else None
            if delay is not None:
                delays_so_far.append(delay)
                rep["delays"].append(dict(step=st.name, delay_s=delay))
            row["delay_s"] = delay
            dd = delay if delay is not None else (float(np.median(delays_so_far)) if delays_so_far else 0.0)
            seen_t = t1 + dd                         # when this step's values were on the output
            held = ch[(ft >= t1 + dd + 0.06) & (ft <= tl + dd - 0.02)]
            if len(held):
                got = np.median(held, axis=0)
                row["got_us"] = [round(float(v)) for v in got]
                row["error_us"] = [round(float(v)) for v in got - exp]
                row["swapped"] = bool(abs(got[0] - exp[1]) <= TOL_US and abs(got[1] - exp[0]) <= TOL_US
                                      and abs(exp[0] - exp[1]) > 2 * TOL_US)
                row["nan"] = any(math.isnan(v) for v in st.cmd)
                prev = got
            else:
                prev = exp
            last_cmd_t = tl
        elif st.cmd is None and last_cmd_t is not None:
            if np.abs(prev[:4] - neutral[:4]).max() > TOL_US:
                # neutral again, after the last command's values had come out (a delay longer
                # than the step would otherwise find the neutral from before it)
                k = np.flatnonzero((ft >= max(last_cmd_t, seen_t + 0.03)) &
                                   (np.abs(ch[:, :4] - neutral[:4]).max(axis=1) <= TOL_US))
                fs_ = float(ft[k[0]] - last_cmd_t) if len(k) else None
                row["failsafe_s"] = fs_
                if fs_ is not None:
                    rep["failsafe"].append(dict(after=steps[st.i - 1].name, failsafe_s=fs_))
            prev = neutral
        rep["steps"].append(row)
    rep["checks"] = checks(rep, neutral)
    return rep


def _grade(value, key, low_is_good=True):
    ok, warn = LIMITS[key]
    if value is None:
        return "NOT RUN"
    return "PASS" if value <= ok else "WARN" if value <= warn else "FAIL"


def checks(rep, neutral):
    out = []

    def add(check, value, unit, status, limit, why):
        out.append(dict(check=check, value=value, unit=unit, status=status, limit=limit, why=why))
    d = [x["delay_s"] for x in rep["delays"]]
    med = float(np.median(d)) if d else None
    add("command -> PPM frame (median)", med, "s", _grade(med, "delay_s"),
        f"<= {LIMITS['delay_s'][0]} s",
        "the policy is set for 0.07 s of command delay and was trained with at most 0.12 s; "
        "about 1.1 s is the PPM queue (bug 1)" + (f"; range {min(d):.3f} to {max(d):.3f} s over {len(d)} changes" if d else ""))
    f = [x["failsafe_s"] for x in rep["failsafe"]]
    fmed = float(np.median(f)) if f else None
    add("last command -> neutral (failsafe)", fmed, "s", _grade(fmed, "failsafe_s"),
        f"<= {LIMITS['failsafe_s'][0]} s", f"{STALE_SEC} s of silence, then the PPM delay")
    errs = [r for r in rep["steps"] if "error_us" in r and not r.get("nan")]
    worst = max((max(abs(e) for e in r["error_us"]) for r in errs), default=None)
    swapped = [r["name"] for r in errs if r.get("swapped")]
    add("channel values (worst error)", worst, "us", "NOT RUN" if worst is None else
        "PASS" if worst <= LIMITS["value_us"][0] else "FAIL", f"<= {TOL_US} us",
        "left and right are swapped (in " + ", ".join(swapped) + ")" if swapped else
        "every channel against float_to_us() of what was sent")
    idle = rep.get("idle_us")
    if idle is None:
        add("idle output", None, "us", "NOT RUN", "neutral", "no frames before the first command")
    else:
        bad = [i + 1 for i in range(NUM_CHANNELS) if i != 2 and abs(idle[i] - neutral[i]) > TOL_US]
        add("idle output (channels 1, 2, 4-8)", max(abs(idle[i] - neutral[i]) for i in range(NUM_CHANNELS) if i != 2),
            "us", "FAIL" if bad else "PASS", "1500 us",
            f"channels {bad} are not at 1500 us with no command" if bad else "neutral with no command")
        if rep["weapon"]:
            add("blade channel at idle (weapon on)", idle[2], "us", "PASS" if abs(idle[2] - BLADE_STOPPED_US) <= TOL_US
                else "FAIL", "1000 us", "blade stopped")
        else:
            add("blade channel at idle (weapon off)", idle[2], "us", "WARN", "1000 us",
                "1500 us = half way on sim2real's own scale (bug 5): check what the Zorro does with "
                "channel 3 before the weapon is ever powered")
    nan = [r for r in rep["steps"] if r.get("nan") and "got_us" in r]
    if nan:
        v = nan[0]["got_us"][0]
        add("NaN command, left tread", v, "us", "FAIL" if v < 1250 else "PASS" if abs(v - NEUTRAL_US) <= TOL_US else "WARN",
            "1500 us", "NaN goes out as full reverse and the failsafe never trips on it (bug 4)" if v < 1250 else
            "NaN is sent as neutral" if abs(v - NEUTRAL_US) <= TOL_US else "NaN is sent as something else")
    share = rep["broken"] / max(rep["frames"] + rep["broken"], 1)
    add("broken frames", share, "share", _grade(share, "broken_share"), f"<= {LIMITS['broken_share'][0]:.1%}",
        "an audio underrun (sim2real pads with gap) or a bad cable/level")
    dev = abs(rep["period_us"] - FRAME_US)
    add("frame period", rep["period_us"], "us", _grade(dev, "period_us"), f"{FRAME_US} +- {LIMITS['period_us'][0]:.0f} us",
        f"spread (1-99 %) {rep['period_spread_us']:.0f} us")
    return out


def _f(x, fmt="{:.3f}"):
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else fmt.format(x)


def write_report(rep, folder):
    folder = Path(folder)
    (folder / "ppm_report.json").write_text(json.dumps(rep, indent=2))
    lines = [f"# PPM bench test: {folder.name}", ""]
    lines += [f"- {n}" for n in rep.get("notes", [])]
    lines += ["", f"{rep['frames']} frames decoded, {rep['broken']} broken. Weapon channels: "
              f"{'on' if rep.get('weapon') else 'off'} (from the blade channel at idle).", "",
              "## Checks", "", "| check | value | | status | limit | |", "|---|---|---|---|---|---|"]
    for c in rep["checks"]:
        fmt = "{:.1%}" if c["unit"] == "share" else "{:.3f}" if c["unit"] == "s" else "{:.0f}"
        lines.append(f"| {c['check']} | {_f(c['value'], fmt)} | {c['unit']} | **{c['status']}** | {c['limit']} | {c['why']} |")
    lines += ["", "## Each step", "", "| step | sent | delay | failsafe | expected ch1-4 | got ch1-8 |", "|---|---|---|---|---|---|"]
    for r in rep["steps"]:
        sent = "-" if r["command"] is None else ", ".join("NaN" if v is None else f"{v:+.2f}" for v in r["command"])
        lines.append(f"| {r['name']} | {sent} | {_f(r.get('delay_s'))} | {_f(r.get('failsafe_s'))} | "
                     f"{' '.join(str(v) for v in r.get('expected_us', [])[:4]) or '-'} | "
                     f"{' '.join(str(v) for v in r.get('got_us', [])) or '-'} |")
    lines += ["", f"Idle (before any command): {rep.get('idle_us')}", ""]
    (folder / "ppm_report.md").write_text("\n".join(lines) + "\n")
    return folder / "ppm_report.md"


# ─── Files ────────────────────────────────────────────────────────────────

def save(folder, x, fs, t0, in_latency, steps, pubs, info):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with wave.open(str(folder / "audio.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    (folder / "clock.json").write_text(json.dumps(dict(fs=fs, t0=t0, input_latency_s=in_latency, **info), indent=2))
    with open(folder / "events.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "kind", "step", "name", "left", "right", "blade", "arm"])
        for s in steps:
            w.writerow([f"{s.t:.6f}", "step", s.i, s.name] + ([""] * 4 if s.cmd is None else [repr(v) for v in s.cmd]))
        for p in pubs:
            w.writerow([f"{p.t:.6f}", "publish", p.step, ""] + [repr(v) for v in p.cmd])


def load(folder):
    folder = Path(folder)
    with wave.open(str(folder / "audio.wav"), "rb") as w:
        fs = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float) / 32767
    clock = json.loads((folder / "clock.json").read_text())
    steps, pubs = [], []
    with open(folder / "events.csv", newline="") as f:
        for r in csv.DictReader(f):
            cmd = None if r["left"] == "" else tuple(float(r[k]) for k in ("left", "right", "blade", "arm"))
            if r["kind"] == "step":
                steps.append(SimpleNamespace(i=int(r["step"]), name=r["name"], t=float(r["t"]), cmd=cmd))
            else:
                pubs.append(SimpleNamespace(t=float(r["t"]), step=int(r["step"]), cmd=cmd))
    steps.sort(key=lambda s: s.i)
    pubs.sort(key=lambda p: p.t)
    return x, fs, clock, steps, pubs


def analyse(folder):
    x, fs, clock, steps, pubs = load(folder)
    dec = decode(x, fs)
    notes = [f"signal: {dec.polarity}" if dec.polarity else f"decoder: {dec.why}"] + clock.get("notes", [])
    ft = clock["t0"] + dec.start / fs
    rep = analyse_frames(ft, dec.ch, dec.broken, steps, pubs, notes)
    with open(Path(folder) / "frames.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t"] + [f"ch{i + 1}" for i in range(NUM_CHANNELS)])
        w.writerows([f"{t:.6f}"] + [f"{v:.0f}" for v in row] for t, row in zip(ft, dec.ch))
    return rep, write_report(rep, folder)


# ─── On the bench ─────────────────────────────────────────────────────────

def run_bench(args):
    import rclpy
    import sounddevice as sd
    from std_msgs.msg import Float32MultiArray
    topic = "/control/channels"
    rclpy.init()
    node = rclpy.create_node("ppm_bench")
    pub = node.create_publisher(Float32MultiArray, topic, 10)
    end = time.monotonic() + 3.0
    while time.monotonic() < end and node.count_subscribers(topic) < 1:
        rclpy.spin_once(node, timeout_sec=0.1)
    others = sorted({i.node_name for i in node.get_publishers_info_by_topic(topic) if i.node_name != "ppm_bench"})
    if node.count_subscribers(topic) < 1:
        sys.exit("Nothing subscribes to /control/channels: start the PPM output first "
                 "(cd nemesis_control/src && python -u sim2real.py).")
    if others and not args.allow_other_publishers:
        sys.exit(f"Other nodes publish /control/channels ({', '.join(others)}): stop them (policy, mux) and "
                 "run only the PPM output, or pass --allow-other-publishers if they are silent.")
    stretch = args.stretch
    blocks, clock, flags = [], [], []
    count = [0]

    def callback(indata, frames, time_info, status):
        blocks.append(indata[:, 0].copy())
        count[0] += frames
        clock.append((count[0], time.monotonic()))
        if status:
            flags.append(str(status))
    steps, pubs = [], []
    stream = sd.InputStream(samplerate=SAMPLE_HZ, channels=1, dtype="float32", device=args.device,
                            blocksize=256, callback=callback)
    print(f"Recording from {stream.device if args.device is None else args.device}; "
          f"{sum(d for _, d, _ in PLAN) * stretch:.0f} s of scripted commands")
    with stream:
        time.sleep(0.5)
        t = time.monotonic()
        for i, (name, dur, cmd) in enumerate(PLAN):
            dur *= stretch
            steps.append(SimpleNamespace(i=i, name=name, t=time.monotonic(), cmd=cmd))
            print(f"  {name}")
            end = t + dur
            if cmd is not None:
                n = 0
                while t + n * PUBLISH_DT < end - 1e-9:
                    wait = t + n * PUBLISH_DT - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
                    now = time.monotonic()
                    pub.publish(Float32MultiArray(data=[float(v) for v in cmd]))
                    pubs.append(SimpleNamespace(t=now, step=i, cmd=cmd))
                    n += 1
            wait = end - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            t = end
        time.sleep(0.5)
        in_latency = float(stream.latency)
    node.destroy_node()
    rclpy.shutdown()
    x = np.concatenate(blocks) if blocks else np.zeros(0)
    n_end, mono = zip(*clock) if clock else ((0,), (0.0,))
    t0 = clock_offset(n_end, mono, SAMPLE_HZ, in_latency)
    folder = Path(args.dir) if args.dir else HERE / "runs" / f"{time.strftime('%Y%m%d_%H%M%S')}_ppm_bench"
    notes = [f"audio input: {args.device or 'default'}, latency {in_latency * 1000:.1f} ms (taken off)"]
    if flags:
        notes.append(f"audio input reported problems {len(flags)} times: {sorted(set(flags))}")
    save(folder, x, SAMPLE_HZ, t0, in_latency, steps, pubs, dict(device=str(args.device), notes=notes))
    return folder


# ─── Self-test ────────────────────────────────────────────────────────────

CASES = {
    # sim2real.py as it is: a 50-frame queue, weapon off, NaN passed through; a plain line input
    "as_is": dict(queue=50, weapon=False, nan_neutral=False, swap=False, out_latency=0.020, invert=False,
                  ac_ms=8.0, gain=0.7, noise=0.01),
    # a fixed node: a 1-frame queue, weapon on, NaN sent as neutral; an inverted, noisier input
    "fixed": dict(queue=1, weapon=True, nan_neutral=True, swap=False, out_latency=0.010, invert=True,
                  ac_ms=3.0, gain=0.3, noise=0.02),
    # treads wired the wrong way round in the node
    "swapped": dict(queue=1, weapon=False, nan_neutral=False, swap=True, out_latency=0.010, invert=False,
                    ac_ms=8.0, gain=0.7, noise=0.01),
}
WANT = {
    "as_is": {"command -> PPM frame": "FAIL", "last command -> neutral": "FAIL", "channel values": "PASS",
              "idle output": "PASS", "blade channel at idle (weapon off)": "WARN", "NaN command": "FAIL",
              "broken frames": "PASS", "frame period": "PASS"},
    "fixed": {"command -> PPM frame": "PASS", "last command -> neutral": "PASS", "channel values": "PASS",
              "idle output": "PASS", "blade channel at idle (weapon on)": "PASS", "NaN command": "PASS",
              "broken frames": "PASS", "frame period": "PASS"},
    "swapped": {"command -> PPM frame": "PASS", "channel values": "FAIL", "idle output": "PASS"},
}


def simulate(case, seed=0):
    """A recording of a made-up PPM node driven by PLAN: (signal, steps, publishes, truth). The node
    is modelled on sim2real.py: its main loop sets the channels every 20 ms from the last command
    (neutral after 0.5 s without one); a generator appends a frame whenever the queue holds no
    more than ``queue`` frames; the sound card plays the queue in order. The truth is when each
    frame really started, so the decoder and the report are checked against it."""
    rng = np.random.default_rng(seed)
    fs = SAMPLE_HZ
    steps, pubs, t = [], [], 1.0
    for i, (name, dur, cmd) in enumerate(PLAN):
        steps.append(SimpleNamespace(i=i, name=name, t=t, cmd=cmd))
        if cmd is not None:
            n = 0
            while n * PUBLISH_DT < dur - 1e-9:
                pubs.append(SimpleNamespace(t=t + n * PUBLISH_DT + rng.uniform(0, 0.002), step=i, cmd=cmd))
                n += 1
        t += dur
    T = t + 1.0
    pt = np.array([p.t for p in pubs])
    loop0 = rng.uniform(0, LOOP_DT)

    def channels(u):
        u = loop0 + math.floor((u - loop0) / LOOP_DT) * LOOP_DT       # the main loop's last pass
        j = int(np.searchsorted(pt, u, side="right")) - 1
        cmd = pubs[j].cmd if j >= 0 and u - pt[j] <= STALE_SEC else None
        if cmd is not None and case["nan_neutral"] and any(math.isnan(v) for v in cmd):
            cmd = None
        ch = expected(cmd, case["weapon"]).astype(int).tolist()
        if case["swap"]:
            ch[0], ch[1] = ch[1], ch[0]
        return ch
    frames, truth, end = [], [], 0
    frame_len = len(ppm_frame([NEUTRAL_US] * NUM_CHANNELS, fs))
    t_gen = 0.0
    while end < T * fs:
        t_gen = max(t_gen, math.ceil(max((end - case["queue"] * frame_len) / fs, 0.0) * 1000) / 1000)
        ch = channels(t_gen)
        f = ppm_frame(ch, fs)
        truth.append((end / fs + case["out_latency"], ch))
        frames.append(f)
        end += len(f)
    x = np.concatenate([-np.ones(int(case["out_latency"] * fs))] + frames)
    # the audio path: AC coupling (the level sags back to zero), smoothed edges, gain, polarity, noise
    w = max(int(case["ac_ms"] * fs / 1000), 3)
    c = np.cumsum(np.concatenate([[0.0], x]))
    lo = np.maximum(np.arange(len(x)) - w + 1, 0)
    x = x - (c[np.arange(len(x)) + 1] - c[lo]) / (np.arange(len(x)) + 1 - lo)
    x = np.convolve(x, [0.25, 0.5, 0.25], mode="same") * case["gain"] * (-1 if case["invert"] else 1)
    x = x + rng.normal(0, case["noise"], len(x))
    return x, steps, pubs, truth


def selftest(keep=None, seed=0):
    base = Path(keep) if keep else Path(tempfile.mkdtemp(prefix="ppm_bench_selftest_"))
    fails = []

    def ok(label, good, detail=""):
        print(f"  {'ok  ' if good else 'FAIL'} {label:48s} {detail}")
        if not good:
            fails.append(f"{case}: {label}")
    # the clock: callbacks come late by a varying amount; the earliest one is close to the truth
    rng = np.random.default_rng(seed)
    n = np.arange(1, 400) * 256
    mono = 12.345 + 0.008 + n / SAMPLE_HZ + rng.exponential(0.003, len(n)) + 0.0005
    case = "clock"
    print("\n=== clock ===")
    got = clock_offset(n, mono, SAMPLE_HZ, 0.008)
    ok("recording start from callback times", abs(got - 12.345) < 0.002, f"{got:.4f} want 12.3450")
    for n_case, (case, spec) in enumerate(CASES.items()):
        print(f"\n=== {case} ===")
        x, steps, pubs, truth = simulate(spec, seed + n_case)
        folder = base / case
        save(folder, x, SAMPLE_HZ, 0.0, 0.0, steps, pubs, dict(device="selftest", notes=[f"self-test case {case}"]))
        rep, path = analyse(folder)
        st = {c["check"]: c for c in rep["checks"]}
        for start, want in WANT[case].items():
            got = [c for name, c in st.items() if name.startswith(start)]
            ok(f"{start}: {want}", bool(got) and got[0]["status"] == want,
               ", ".join(f"{c['status']} ({_f(c['value'])})" for c in got) or "missing")
        # every measured delay against when the first changed frame really started
        tt = np.array([a for a, _ in truth])
        tc = np.array([c for _, c in truth], dtype=float)
        worst = 0.0
        for d in rep["delays"]:
            s = next(s for s in steps if s.name == d["step"])
            p = next(p for p in pubs if p.step == s.i)
            prev = tc[np.searchsorted(tt, p.t) - 1]
            k = np.flatnonzero((tt >= p.t) & (np.abs(tc[:, :4] - prev[:4]).max(axis=1) > TOL_US))
            if len(k):
                worst = max(worst, abs(d["delay_s"] - (tt[k[0]] - p.t)))
        ok("delays match the made-up node (within 2 ms)", bool(rep["delays"]) and worst < 0.002,
           f"{len(rep['delays'])} delays, worst {worst * 1000:.2f} ms")
        want_fs = STALE_SEC + (1.15 if case == "as_is" else 0.05)
        f = [x["failsafe_s"] for x in rep["failsafe"]]
        ok("every failsafe about 0.5 s + the delay", bool(f) and all(abs(v - want_fs) < 0.1 for v in f),
           ", ".join(f"{v:.3f}" for v in f) + f" want about {want_fs:.2f}")
        if case == "as_is":
            med = next(c["value"] for c in rep["checks"] if c["check"].startswith("command -> PPM"))
            ok("delay about the 50-frame queue", med is not None and 1.0 < med < 1.25, f"{_f(med)} s")
        ok("report written", path.exists())
    print(f"\nreports in {base}")
    print("SELFTEST PASSED" if not fails else f"SELFTEST FAILED: {len(fails)}: " + "; ".join(fails))
    return not fails


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bench", action="store_true",
                    help="run it: confirms the trainer cable is unplugged from the Zorro (or the robot is off)")
    ap.add_argument("--device", help="audio input (number or name; see --list-devices)")
    ap.add_argument("--list-devices", action="store_true", help="list the audio devices and stop")
    ap.add_argument("--dir", help="the run folder (default SIM2REAL/runs/<date_time>_ppm_bench)")
    ap.add_argument("--stretch", type=float, default=1.0,
                    help="make every step this many times longer (if the delay is over about 1.3 s)")
    ap.add_argument("--allow-other-publishers", action="store_true",
                    help="go on although other nodes publish /control/channels (only if they are silent)")
    ap.add_argument("--analyse", metavar="RUN", help="report a saved recording again")
    ap.add_argument("--selftest", action="store_true", help="check the decoder and the report on made-up signals")
    ap.add_argument("--keep", metavar="DIR", help="with --selftest: keep the made-up runs here")
    ap.add_argument("--seed", type=int, default=0, help="with --selftest: different made-up noise")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest(args.keep, args.seed) else 1)
    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return
    if args.analyse:
        folder = Path(args.analyse)
    else:
        if not args.bench:
            ap.error("pass --bench to confirm the trainer cable is unplugged from the Zorro (or the robot is off); "
                     "this script sends full-stick commands")
        if args.device is not None and args.device.isdigit():
            args.device = int(args.device)
        folder = run_bench(args)
    rep, path = analyse(folder)
    print(f"{folder}: {path}")
    for c in rep["checks"]:
        print(f"  {c['status']:8s}{c['check']}: {_f(c['value'], '{:.3f}' if c['unit'] == 's' else '{:.0f}' if c['unit'] == 'us' else '{:.3g}')} {c['unit']}")


if __name__ == "__main__":
    main()
