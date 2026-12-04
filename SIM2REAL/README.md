# SIM2REAL: measure the real robot, then make the simulator match it

Drives Nemesis alone (no opponent needed), records every command next to the
camera video and the IMU on one clock, and turns the recording into the numbers
the training simulator needs. The goal is that a drive in `auton_training`
and the same drive on the floor look the same before the fight.

It does not copy the fight system. It runs the same camera, detector,
homography, radio and PPM output the fight uses, because those are the things
being measured, and replaces only the policy with a test pilot.

```
camera -> dashboard (YOLO, homography) -> /nemesis/centroid --+
robot IMU -> /nemesis/imu ------------------------------------+--> test pilot --> /control/channels --> PPM --> Nemesis
                                                              |         (or the real policy, flown against a phantom opponent)
                                                              +--> recorder --> runs/<name>/
runs/<name>/ --> analyze.py --> the robot's numbers, a simulator replay of the same commands, suggested ranges
```

## Pieces

| File | What it does |
|---|---|
| `maneuvers.py` | The test drives: named, timed throttle and turn commands |
| `test_pilot.py` | ROS node. Plays a list of maneuvers on `/control/channels`, with the safety rules below |
| `settings.yaml` | The floor (arena, keep-out boxes, `margin_ft`), the pilot's other limits and the mixer's `half_track_ft`. Check it against the floor before a session |
| `phantom_opponent.py` | ROS node. Publishes a made-up `/opponent/centroid` so the real `saw_policy_node` can be flown with no enemy in the arena |
| `recorder.py` | ROS node. Writes one run folder (format below) |
| `fake_robot.py` | ROS node. Stands in for robot, camera and IMU: turns `/control/channels` into `/nemesis/centroid` and `/nemesis/imu` using the simulator's drive model with numbers you choose. For dry runs and tests |
| `analyze.py` | Reads a run folder: fits the robot's numbers, replays the commands in the simulator, writes the report |
| `robot_report.py` | Reads a run folder: the robot checks (PASS, WARN or FAIL) and the robot's measured numbers, written into the folder as `robot_report.md` and `.json`. Numpy only. See Robot checks |
| `ppm_bench.py` | The PC's PPM output on its own, no robot: command to PPM delay, failsafe, channel values. See Robot checks, "The PPM bench test" |
| `run.sh` | Starts a session: `--dry` (fake robot, nothing leaves the PC) or the real robot |
| `runs/` | One folder per session. Not in git |

## The clock

Everything is stamped with Unix time in seconds (`time.time()`) on the one PC
that runs the whole system. Commands, positions, IMU samples and video frames
can then be lined up by that number alone.

## A run folder

`runs/<YYYYmmdd_HHMMSS>_<name>/`

| File | One row per | Columns |
|---|---|---|
| `meta.json` | | `name`, `started` (Unix s), `source` (`robot` or `fake`), `arena_ft` (`[width, height]`), `maneuvers` (the list played, with their settings: one entry per start, as fitted to the floor, with `t_start` and the position and heading it started from), `mixer` (`half_track_ft`, `tread_k`), `limits` (the safety settings), and for a fake run `truth` (the numbers the fake robot used; the drive model's and the delays' names are those of `plant.py`) |
| `commands.csv` | message on `/control/channels` | `t, left, right, blade, arm` (each -1..1, as sent). Under override these are the driver's sticks |
| `events.csv` | thing that happened | `t, event, maneuver, detail`. Events: `maneuver_start`, `maneuver_end`, `abort`, `waiting`, `override_press` (the pilot pressed OVERRIDE), `override_pressed` or `override_press_failed` (whether the dashboard showed it on), `session_stopped` (the pilot ended the session early: a press that failed). `override_on` and `override_off` are every change of `/nemesis/override`, noted by the recorder. Rows are in order of arrival: sort by `t` |
| `position.csv` | message on `/nemesis/centroid` | `t, t_stamp, x_ft, y_ft, coasting` (`t` = when it arrived, `t_stamp` = the message's own stamp, `coasting` = 1 when the tracker was extrapolating) |
| `opponent.csv` | message on `/opponent/centroid` | same columns (empty when there is none) |
| `imu.csv` | message on `/nemesis/imu` | `t, t_stamp, yaw_rad, gyro_z, accel_x, accel_y` |
| `video.mp4`, `frames.csv` | camera frame | `frame, t` (when the frame was grabbed). Written by the dashboard backend when it is started with `--record DIR`; absent in a dry run |
| `vision.csv` | camera frame the detector processed | `t_grab, t_out, seq, n_det`, then `nem_` and `opp_`, each with `px, py, x, y, seen, conf`. Written with `video.mp4`; the camera numbers in the report need it |
| `camera.json` | | the camera and detector settings, `frame_size`, `record_size`. Written with `video.mp4` |
| `logs/` | | What each program printed. `test_pilot.log` says in words what the pilot did and what it waited for |

A flight of the policy (`run.sh --policy`) has one entry in `maneuvers` (the
policy, its settings file and the phantom), the mixer and `stale_s` of
`saw_policy.yaml`, and only override events.

Arena coordinates are the policy's: feet from a corner, x and y along two
walls, heading counter-clockwise from +x seen from above.

## Commands

The pilot thinks in `throttle` and `turn` (each -1..1) and mixes them into
treads exactly as the fight code does (`auton_training/deploy.py`):

```
tread_k = half_track_ft * YAW_RATE_MAX / V_MAX_FT
scale   = max(1, |throttle| + tread_k * |turn|)
left    = (throttle - tread_k * turn) / scale
right   = (throttle + tread_k * turn) / scale
```

It publishes `[left, right, blade, arm]` at the simulator's control rate
(every 0.03 s). Blade is held at -1 (stopped) and arm at 0, always: weapon
tests are not built.

## The test drives and what each one measures

| Maneuver | Command | Measures (name in `auton_training/config.py`) |
|---|---|---|
| `still` | nothing for 2 s | position and IMU noise |
| `step` | throttle 0 to a level, hold, back to 0. Levels 0.3, 0.6, 1.0, forward and reverse | top speed (`v_max`), how fast it gets there (`tau`, traction), reverse speed, dead zone (`deadband`), delay from command to movement (`act_lag` + `obs_lag`) |
| `spin` | turn 0 to a level, hold, back to 0, both ways, no throttle | turn rate (`yaw`, `yaw_gain`), turn acceleration (`alpha`), left/right difference |
| `arc` | steady throttle with steady turn | speed lost while turning (`bleed`), sideways slip (`grip`) |
| `straight` | steady throttle, no turn | drift to one side (`pull`) |
| `doublet` | throttle forward then back in quick succession | delay and response, cross-checked |

`python SIM2REAL/maneuvers.py` lists every maneuver, the floor it needs and the
sessions (`standard`: all of the above; `quick`: five of them; `checks` and `speed`: the robot checks, see Robot checks).

How long and how hard each one runs is set from the free floor in front of the
robot, so it fits a small test floor as well as the 48 ft arena. The pilot
works out how far the maneuver could take a robot as fast as the simulator
allows (the top of its training ranges, 22.2 ft/s and 8.6 rad/s today, at full
speed from the first instant until 0.5 s after the command ends). A straight
drive needs that distance along its line, in a fan either side of the heading;
one that turns needs it all round. If it does not fit, the hold is shortened,
down to 0.5 s (1.5 s for `straight`). If it still does not fit, the level is
lowered, but only as far as `min_share` in `settings.yaml` allows. That is 1.0
as shipped: a full-throttle step stays a full-throttle step and the pilot
waits for the driver to make room. On a small floor set it lower.

## Safety rules of the test pilot

The floor is in `settings.yaml`. As shipped it is the 48 ft BattleBox as the
simulator has it (`auton_training/saw_walls.py`): the band along the y = 0
wall and the three wall blocks are keep-out boxes. Anything else on the real
floor (kill saws) has to be added there as a box. The robot's centre keeps
`margin_ft` (5 ft) from every wall and box.

1. It publishes nothing while `/nemesis/override` is true (the driver has the
   robot), and nothing until it has been false at least once. A maneuver that
   was running is aborted, and the pilot goes silent at once.
2. It stops when our position or the IMU is older than `stale_s`, or the
   override switch itself has been silent that long. A maneuver that was
   running is aborted: the pilot sends zero treads for `brake_s` (1 s), then
   nothing, so the robot is told to stop at once and not after the 0.5 s the
   PPM output takes to notice silence. Between maneuvers it just sends nothing.
3. Before a maneuver it checks the robot is standing still and that the
   maneuver, at the fastest speed the simulator allows, stays inside the arena
   by `margin_ft` and outside every keep-out box. If not, it waits and says
   why. When everything is right it waits another `settle_s` (3 s), which is
   the driver's time to take the robot first, and then starts.
4. During a maneuver it aborts (zero treads for `brake_s`, then nothing) when
   the robot is within `margin_ft` of a wall or a keep-out box, or will be
   within `stop_s` (0.4 s) at the speed the camera sees it moving. An aborted
   maneuver is played again from its start, `tries` (2) times in all.
5. Between maneuvers the driver puts the robot back with the sticks (override
   on, drive, override off). The pilot does not drive itself back.
6. Weapon channels stay off (weapon tests are not built).

Heading. The camera gives none, and the pre-check needs one. It starts as
`initial_heading_deg` (or `--heading`) at the moment the pilot first gets the
robot, so set the robot down facing that way. With the IMU it then follows the
IMU as `saw_policy_node` does (`deploy.HeadingEstimator`). That estimator's
check of the heading against the way the robot pulls away is armed again at
the start of every step and straight drive, so a robot set down facing the
wrong way is put right on its first step above 0.3 throttle.

### Without the IMU (`--no-imu`)

For as long as the IMU link is down. Rule 2 then ignores the IMU, "standing
still" is judged from the camera alone, and the heading comes from the
operator's starting heading and the direction of travel:

- Each time the robot pulls away from rest and covers 1.5 ft in a straight
  line, the heading becomes that line (turned round if the treads were told to
  go backwards). This uses every command on `/control/channels`, the driver's
  sticks included.
- In between, the doubt in the heading grows by the most the robot could have
  turned on the turn commands it was given. After any spin or arc, and after
  the driver has turned the robot round, the heading is unknown.
- The pre-check allows for the doubt: a wider fan either side of the heading,
  and with the heading unknown a straight drive needs its room all round. If
  it has not got that, the pilot first plays a short slow hop (`heading_probe`)
  to find the heading, if that has room all round; otherwise it waits.
- So when you put the robot back, finish by driving it straight for 2 ft or
  more, forward or backward. That tells the pilot which way it faces.

A spin on the spot cannot be measured without the IMU (the camera sees no
turning); it is still played and recorded on video.

## Robot checks

The checks measure what the robot really does before the pilot or the policy
relies on it: how late it starts and stops after a command, how long it keeps
going when the commands stop or OVERRIDE is pressed, and which way it turns.
The `speed` session then measures its top speed. `robot_report.py` turns the run
folder into the numbers and a PASS, WARN or FAIL for each check.

Nothing in this section has been run on the robot yet.

### The sessions

`checks` is about 32 s of driving. Before each maneuver the pilot waits until the
robot is still, the room is right and `settle_s` (3 s) has passed, so a session
takes longer than that.

| Maneuver | Plays | Ends with | Measures |
| --- | --- | --- | --- |
| `still` (first and last) | nothing, 2 s | | camera scatter at rest, IMU noise |
| `latency_fwd`, `latency_rev` (twice each) | throttle +0.3 or -0.3, about 1 s | zero | command to moving, and to stopped |
| `failsafe_stop` | throttle +0.3, about 1 s | silence | how long it keeps going when the commands stop |
| `override_stop` | throttle -0.3, about 1 s | override | how long it keeps going after OVERRIDE is pressed |
| `turn_check_ccw`, `turn_check_cw` | throttle +0.3 with turn +0.3 or -0.3, about 1 s | zero | which way it turns, by the command, the IMU and the camera |

`speed` is about 35 s of driving: steps (throttle 0.3, 0.6 and 1.0, forward and in
reverse, 1.5 s each) and spins (turn 0.6 and 1.0, both ways). Run it after the
checks, with `cmd_lag_s` set (below).

### Stop modes

A maneuver ends in one of three ways (`stop` in `maneuvers.py`):

| Mode | What the pilot does at the end | What it measures |
| --- | --- | --- |
| `zero` | sends zero treads through the tail | the stop after a zero command |
| `silence` | sends nothing at all | the failsafe: the PPM output centres the sticks 0.5 s after the last command |
| `override` | presses OVERRIDE on, then sends nothing | how long the robot keeps going after OVERRIDE, until the driver's centred sticks take over |

### Safety for the OVERRIDE check

The `override_stop` check hands the robot from the pilot to the driver. Before it runs:

- The driver holds the transmitter with the sticks centred. While OVERRIDE is on
  the robot follows the sticks, so sticks that are not centred at the press keep
  it moving.
- The pilot only ever presses OVERRIDE on. It sends the same message the dashboard
  button sends, to `dashboard_ws` in `settings.yaml` (`ws://127.0.0.1:8080/ws`).
  It never releases it.
- After the press the pilot waits. The driver releases OVERRIDE on the dashboard
  page (http://localhost:8080) once the robot has stopped and the arena is clear.
  The pilot carries on from there.
- If the dashboard does not show OVERRIDE on within 2 s of the press, `events.csv`
  has `override_press_failed`, the pilot stops the maneuver with zero treads and
  ends the session (`session_stopped`): the dashboard is also the driver's way to
  take the robot, and it did not answer. Find out why before driving again. Keep
  the dashboard in view, and be ready to press OVERRIDE there yourself.
- `--override-via none` skips the OVERRIDE checks. `topic` is for the dry run
  only: it presses a fake switch in `fake_robot.py`.

### The command lag: `cmd_lag_s`

`cmd_lag_s` in `settings.yaml` is how late the robot answers a command: from a
message on `/control/channels` to the treads moving. The pilot adds it to every
maneuver's room and to how far ahead it looks when it aborts.

- It ships at 1.2 s. That is not a measurement. The PPM output's queue is about
  1.1 s (`docs/state_machine.md`, bug 1), and 1.2 s is what the code implies.
- Start at 1.2. After the first `checks` run, set it to the report's suggestion,
  which is command to treads plus 0.1 s. `run.sh --cmd-lag S` does the same for
  one session.
- At 1.2 s the checks need about 18 to 22 ft of floor ahead of or behind the
  robot. A full-throttle step needs about 70 ft, which the 48 ft arena does not
  have, so the pilot waits for the driver to make room (`min_share: 1.0`).
  `python SIM2REAL/maneuvers.py --cmd-lag S` prints the room each maneuver needs
  for any lag.

### The order

1. **Dry run, on the club PC:** `SIM2REAL/run.sh --dry --maneuvers checks`. A fake
   robot stands in for the robot, camera and IMU, and nothing leaves the PC. It
   runs with a command lag of 0.2 s, not `cmd_lag_s`. The fake robot answers about
   0.07 s late and has no PPM queue, so this shows that the chain and the report
   work, not how the robot behaves. There is no camera, so the grab-clock, detector
   and command-to-treads checks show NOT RUN; that is expected. Then run
   `python SIM2REAL/robot_report.py SIM2REAL/runs/<run>` on its folder.
2. **The real robot:** `SIM2REAL/run.sh --maneuvers checks`. It lists what it will
   start and waits for `drive`. Before typing that: weapon off and locked, nobody
   in the arena, the driver at the transmitter, the arena and `keep_out` in
   `settings.yaml` matched to the floor, and the robot set down facing
   `initial_heading_deg` (or give `--heading`).
3. **The report:** `python SIM2REAL/robot_report.py SIM2REAL/runs/<run>` writes
   `robot_report.md` and `robot_report.json` into the run folder and prints each
   check. Read the checks table first. A turn-direction FAIL means the pilot would
   steer the wrong way, so fix that before any drive at speed.
4. **Set the lag:** put the suggested `cmd_lag_s` into `settings.yaml` (or pass
   `--cmd-lag S` to `run.sh`). With the PPM queue as it is, the timing checks will
   FAIL at about 1.1 s. That is bug 1 (`docs/state_machine.md`) showing itself, and
   the suggested number is the one the pilot needs.
5. **Speed:** `SIM2REAL/run.sh --maneuvers speed` on the same floor, then
   `robot_report.py` on that run. The lag sets how much room the speed maneuvers
   ask for.

### The checks and their limits

The report grades each check against two limits, the PASS limit and the WARN limit.
Past the WARN limit it is FAIL. For the "at least" checks the comparison is the
other way round. NOT RUN means the run had nothing to grade. The limits are
starting points, set from the simulator's ranges and the pilot's settings. Change
`LIMITS` at the top of `robot_report.py` when the robot says otherwise.

| Check | PASS | WARN | Notes |
| --- | --- | --- | --- |
| command -> position shows it moving | up to 0.26 s | up to 0.5 s | the whole loop the policy lives with; it was trained for at most 0.26 s |
| command -> treads | up to 0.12 s | up to 0.3 s | PPM output, transmitter, radio and ESCs, plus a frame of camera exposure. `cmd_lag_s` comes from this |
| stop command -> slowing | up to 0.12 s | up to 0.3 s | as above, for a zero command |
| commands stop -> slowing (failsafe) | up to 0.65 s | up to 0.9 s | the PPM output's 0.5 s, then the same chain |
| OVERRIDE pressed -> slowing | up to 0.35 s | up to 0.85 s | dashboard, `/nemesis/override`, then the mux's centred sticks. Between the limits, nothing came through the mux and the failsafe stopped it |
| positions per second | at least 30 | at least 20 | the pilot steps every 0.03 s |
| longest gap in Nemesis fixes during a maneuver | up to 0.15 s | up to `stale_s` (0.5 s) | a gap longer than `stale_s` stops the pilot |
| frame grabbed -> positions published (95 %) | up to 0.06 s | up to 0.10 s | detector, homography and tracker (`vision.csv`) |
| position scatter at rest | up to 0.15 ft | up to 0.30 ft | camera, detector and homography noise |
| frames with Nemesis detected | at least 98 % | at least 90 % | of the frames the detector processed |
| frames with an 'opponent' (robot alone) | up to 1 % | up to 5 % | a phantom opponent; only meaningful with nothing else on the floor |
| turn direction, each turn check | same sign as the command | none | see below |

A turn check passes when the IMU and the camera that saw the turn agree with the
command. It is NOT RUN when neither saw it clearly. A FAIL says which fault it is:
the camera frame is mirrored (bug 3 in `docs/state_machine.md`), the gyro sign is
the wrong way round (`gyro_sign` in `settings.yaml`), or the tread channels are
swapped or the mixer's sign is wrong. When only one of them saw the turn, the
message says so.

### What the report measures

- **Timing:** when the robot starts and stops after a command, by the camera on
  two clocks (the frame's grab time from `vision.csv`, and when the position
  reached the recorder from `position.csv`) and by the IMU. "Camera minus IMU" is
  how much later the camera sees a move.
- A start or stop time is where a fitted curve bends: where the robot began to
  move, or began to slow down. That is earlier than any "moved 0.3 ft" threshold,
  and it does not depend on how hard the robot accelerates.
- **Failsafe and OVERRIDE:** time to slowing, time to rest (95 %), and the distance
  covered after slowing began.
- **Speed:** steady speed per throttle level, with its error; time to reach 90 %
  of it; time and distance to stop. A level still speeding up at the end of its
  hold is flagged, so its speed is then only a lower limit.
- **Spins:** yaw rate from the gyro, in rad/s.
- **Camera:** frame rate (`frames.csv`), detector rate and frames skipped, grabbed
  to published, grabbed to received over ROS, delivery over ROS, positions per
  second, coasted share, detection and confidence, opponent share, and scatter at
  rest.

The numbers are medians over the maneuvers that show them. The ± is how well the
data pin the moment. `robot_report.md` has them as tables; `robot_report.json`
has the same numbers.

### Without the IMU, or without the recording

- With `--no-imu` the IMU numbers are missing, the turn check uses the camera
  alone, and spins cannot be measured.
- Without `vision.csv` (a dashboard run without `--record`) there is no grab clock
  and no camera timing from the grab, so no command-to-treads number and no
  suggested `cmd_lag_s`. `run.sh` always records in robot mode. The dry run has no
  camera at all, so it writes no `vision.csv`, `frames.csv` or `camera.json`.
- The columns of `vision.csv` and the fields of `camera.json` are in
  `nemesis_dashboard/README.md`.

### Comparing runs

`python SIM2REAL/robot_report.py RUN_A RUN_B --compare OUT.md` writes the runs
side by side: camera settings, frame rates and latencies, the timing and speed
numbers, and each check's status. Each run folder still gets its own report. Use it
for a camera change (model, size, capture rate), or to see a fix: run the same
`checks` session before and after, on the same floor.

### Self-test

`python SIM2REAL/robot_report.py --selftest` makes three runs with known numbers
and checks the report against them: `healthy`, `ppm_queue` (a 1.12 s queue) and
`bad_camera` (a mirrored frame, gaps, phantom opponents, a noisy position, no
`vision.csv` and no IMU). It ends with `SELFTEST PASSED`, or lists what failed and
exits with status 1. `--seed N` changes the made-up noise, and `--keep DIR` keeps
the runs and reports. Run it after any change to `robot_report.py`.

### The PPM bench test (no robot)

`ppm_bench.py` measures the PC's PPM output on its own: the trainer cable
unplugged from the Zorro, the robot off. It publishes scripted commands on
`/control/channels`, records the PPM signal back into the PC, decodes every
frame and reports:

| Check | PASS | WARN | Notes |
| --- | --- | --- | --- |
| command -> PPM frame | up to 0.10 s | up to 0.30 s | bug 1 in `docs/state_machine.md`: about 1.1 s is the PPM queue |
| last command -> neutral (failsafe) | up to 0.65 s | up to 0.90 s | 0.5 s of silence, then the PPM delay |
| channel values | within 30 us | | every channel against what was sent; says if left and right are swapped |
| idle output | 1500 us | | channels 1, 2 and 4 to 8 with no command |
| blade channel at idle | 1000 us | | WARN at 1500 us with the weapon off (bug 5) |
| NaN command | 1500 us | | FAIL at 1000 us: NaN goes out as full reverse (bug 4) |
| broken frames | up to 0.1 % | up to 1 % | audio underruns, a bad cable or level |
| frame period | 22.5 ms +- 0.15 | +- 0.4 | |

1. Start only the PPM output, with ROS sourced:
   `cd nemesis_control/src && python -u sim2real.py` (put `NEMESIS_PPM_WEAPON=true`
   in front to test the blade and arm channels too). Nothing else may publish
   `/control/channels`; the script checks and stops.
2. Bring the signal back in: a cable from the headphone output to a line or mic
   input (`--device`, `--list-devices` lists them), or on PipeWire or PulseAudio
   the output's monitor, which leaves out the DAC and the cable:
   `PULSE_SOURCE="$(pactl get-default-sink).monitor" python SIM2REAL/ppm_bench.py --bench --device pulse`.
3. `python SIM2REAL/ppm_bench.py --bench` (the flag confirms the cable is
   unplugged: the script sends full-stick commands). It takes about 25 s and writes
   `SIM2REAL/runs/<date_time>_ppm_bench/` with `audio.wav`, `events.csv`,
   `clock.json`, `frames.csv`, `ppm_report.md` and `ppm_report.json`.

`--analyse RUN` reports a saved recording again. `--stretch 2` doubles every
step, for a delay over about 1.3 s. `--selftest` checks the decoder and the report
on made-up recordings of a PPM node modelled on `sim2real.py` (as it is, fixed,
and with the treads swapped), through an AC-coupled, inverted and noisy input.

### The analyze.py caveat

`analyze.py` is not the tool for the delay. Its delay fit is bounded at 0.8 s
(`d_cam` and `d_imu` in its `LIMITS`, and the bounds in `first_order`). A robot
about 1.1 s late would pin at that bound. The other fitted numbers are fitted
together with the delay, so they may be off too. Take the delay from
`robot_report.py` until that bound is raised.

## The ways to use it

- **Check the robot:** `run.sh --maneuvers checks`, then `robot_report.py`. See Robot checks.
- **Measure the robot:** `run.sh` plays the test drives; `analyze.py` fits the numbers.
- **Check the policy:** `run.sh --policy` flies the real `saw_policy_node`
  against a phantom opponent and records it the same way; `analyze.py` replays
  the same commands in the simulator and shows where the two paths part.

```sh
SIM2REAL/run.sh --dry                     # rehearsal: fake robot, nothing leaves the PC (also --dry --policy, --dry --no-imu)
SIM2REAL/run.sh --dry --fake "--plant v_max=0.7 tau=0.15 --obs-lag 0.12"    # a fake robot with other numbers
SIM2REAL/run.sh                           # the real robot; asks before it starts anything. Not yet run on hardware
SIM2REAL/run.sh --maneuvers checks        # the robot checks on the real robot (see Robot checks)
SIM2REAL/run.sh --no-imu --heading 90     # the real robot without the IMU, set down facing +y
SIM2REAL/run.sh --help                    # every option
```

The dry run includes a stand-in for the driver: when the pilot waits for room,
it takes the fake robot (override on), drives it to where the maneuver fits
and gives it back, so a whole session runs unattended.
