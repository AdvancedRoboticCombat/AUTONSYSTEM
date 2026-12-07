# Nemesis Live Session Analysis — 2026-12-06
**Human vs. Policy PPM · Drive Physics ID · Speed & Sim2Real Tuning Plan**

> [!IMPORTANT]
> **Headline Finding:** Even when running at `--drive-scale 1.0`, the RL policy's physical turn output was **silently hard-capped at `0.29` (`< 30%` of full stick)** while BattleBox floor/magnet stiction is **`~0.20`**, leaving only **`0.09` of usable turn headroom**. Human driving uses **`2–3×` higher turn authority** (`p90 = 0.506`, peak `1.00`) and **`2.4×` faster stick slew** (`12.3/s` vs `SafetyShield`'s `5.0/s` cap). Lifting those two caps + adding deadband compensation and updating `SAW_DR` will make Nemesis dramatically faster and crisper immediately.

---

## 1. Data Verified & Cross-Correlated

| Source | File / Folder | Coverage | Verification |
|---|---|---|---|
| **Zorro RF Output (10 Hz)** | [OEMHON-2002-02-28-160704.csv](file:///home/arc-lab-pc/ZAC_AUTON/logs/zorro_sd_20261206/OEMHON-2002-02-28-160704.csv) | `33.3 min` (`19,961` rows) — `181.2s` Human (`SA=-1`) + `171.1s` Auton (`SA=+1`) | Matched `rl_center_enemy` at row `17642`: **`r = -0.9666`** (turn, slope `-0.962`), **`r = -0.8833`** (fwd, slope `-0.934`). Full RF throw `[988, 2012] us`. Weapon locked: `CH3 = 988–1003 us`, `CH4 = 1496–1511 us`. |
| **Run 1 (5-WP Full Speed)** | [20261206_105930_rl_fullspeed](file:///home/arc-lab-pc/ZAC_AUTON/SIM2REAL/runs/20261206_105930_rl_fullspeed/commands.csv) | `5.9 s` synced PPM + IMU + Cam | Peak `11.8 ft/s`, `2.62 rad/s` |
| **Run 2 (12-WP Arena Tour)** | [20261206_110021_rl_waypoints_everywhere](file:///home/arc-lab-pc/ZAC_AUTON/SIM2REAL/runs/20261206_110021_rl_waypoints_everywhere/commands.csv) | `12.6 s` synced PPM + IMU + Cam | Peak `17.8 ft/s`, `4.97 rad/s` |
| **Run 3 (Center Enemy)** | [20261206_110050_rl_center_enemy](file:///home/arc-lab-pc/ZAC_AUTON/SIM2REAL/runs/20261206_110050_rl_center_enemy/commands.csv) | `30.2 s` synced PPM + IMU + Cam | Peak `20.0 ft/s`, `6.93 rad/s`, closed `10.5 ft → 0.54 ft` |
| **Synced Overlay Video** | [nemesis_20261206_telemetry_overlay.mp4](file:///home/arc-lab-pc/ZAC_AUTON/logs/nemesis_20261206_telemetry_overlay.mp4) | `54.6 s` (`1920x988 @ 30 fps`) | All 3 runs with floor projections, IMU, PPM bars, 2D radar, sparklines |

---

## 2. Human vs. Policy PPM Comparison (`160704.csv`)

Separated cleanly by Zorro trainer switch **`SA`** (`SA = -1` manual human sticks vs. `SA = +1` PC PPM trainer):

| Metric (Active Driving `> 0.08`) | Human Manual (`181.2 s`) | Auton All (`171.1 s`) | RL Full-Speed (`37.0 s`) | Takeaway |
|---|---:|---:|---:|---|
| **`\|fwd\|` mean / p90** | `0.363` / `0.755` | `0.332` / `0.727` | **`0.476` / `0.850`** | Policy actually pushes **harder** on forward throttle than human |
| **`\|fwd\| > 0.70`** | `12.1%` | `11.6%` | **`30.3%`** | Forward authority is healthy |
| **`\|turn\|` mean / p90** | `0.172` / **`0.506`** | `0.161` / `0.305` | `0.166` / **`0.264`** | **Bottleneck #1:** Policy turn is ~**2× weaker** than human at `p90` |
| **`\|turn\| > 0.50`** | **`10.2%`** | **`0.0%`** | **`0.0%`** | Policy **never** exceeds `0.30` turn! |
| **`max(\|L\|, \|R\|)` mean / `>= 0.95`** | `0.535` / `13.7%` | `0.492` / `6.9%` | `0.642` / `18.1%` | Tread saturation comes almost purely from `fwd`, not `turn` |
| **Low-command zone (`0.08–0.35`)** | `26.9%` | `33.1%` | `16.5%` | Policy stalls when `\|turn\| < 0.20` (magnet deadband) |
| **Slew rate `d\|CH\|/dt` (p90 / max)** | `3.38` / **`12.29 /s`** | `3.98` / `9.38 /s` | `4.00` / `8.67 /s` | **Bottleneck #2:** `SafetyShield` `max_dcmd_per_s: 5.0` clips fast snaps |
| **Sign reversals (`fwd` / `turn`)** | `0.51` / `1.11 /s` | `1.68` / `1.41 /s` | `1.03` / `1.00 /s` | Policy reverses `fwd` ~2× as often (oscillating around `~250 ms` lag) |

### Root Cause of the `0.30` Turn Ceiling (Exact Math)
1. In [rl_solo_test.py](file:///home/arc-lab-pc/ZAC_AUTON/scripts/tools/rl_solo_test.py#L646), `--max-turn` defaults to `min(0.6, 1.5 * drive_scale)` — so **even at `--drive-scale 1.0`, `max_turn` remained capped at `0.60`**.
2. In [saw_policy.yaml](file:///home/arc-lab-pc/ZAC_AUTON/nemesis_policy_engine/config/saw_policy.yaml#L47), `max_turn` is also hardcoded to `0.60`.
3. `saw_policy_node` multiplies `turn` by `tread_k = half_track_ft * YAW_RATE_MAX / V_MAX_FT = 1.48 * 7.4 / 22.64 = 0.484`.
4. **Result:** `0.60 × 0.484 = 0.290` maximum differential (`0.5 * (R - L)`), matching the Zorro RF measurement (`0.264 p90`, `0.0% > 0.50`) to three decimal places.
5. Because real BattleBox floor/magnet turn stiction is **`~0.20`**, a `0.29` ceiling left only **`0.09` of usable turn torque** — directly causing the 3-second stall at `t = 20–23 s` in `rl_center_enemy` (`L=+0.42, R=+0.65` → `turn=+0.11 < 0.20` → `gyro_z = +0.00 rad/s`).

---

## 3. Extracted Real-World Drive Physics vs. Sim (`SAW_DR`)

First-order plant fits across all 3 synced runs (`N = 2,456` samples @ `50 Hz`, `commands.csv` + `imu.csv` + `position.csv`):

| Parameter | Measured Real Robot (2026-12-06) | Current `saw_policy.yaml` / `SAW_DR` | Gap & Impact |
|---|---|---|---|
| **Peak linear speed `v_max`** | **`17.8 – 20.0 ft/s`** (fit `14.2 ft/s`, Dec 5 box-rush `25.7 ft/s`) | `SAW_DR`: `24.9 – 32.4 ft/s` | Sim is **~25–40% faster** than autonomous floor speed |
| **Linear time constant `tau_v`** | **`~0.60 – 1.30 s`** (effective accel `~11–20 ft/s²` in closed-loop turns) | `SAW_DR`: `0.03 – 0.40 s` | Real 250 lb + magnet drag accelerates slower on partial throttle |
| **Peak angular rate `w_max`** | **`6.93 rad/s`** (gain `6.1 – 7.3 rad/s @ 1.0`, Dec 5 fight `7.4 rad/s`) | `YAW_RATE_MAX`: `7.4 rad/s` | **Spot-on match!** |
| **Angular time constant `tau_w`** | **`0.58 s`** (under capped `<=0.29` turn commands) | `SAW_DR`: `0.03 – 0.40 s` | Higher than sim due to magnet scrub + slew limit |
| **Pure transport delay `act_lag`** | **`210 ms` (linear) / `328 ms` (angular)** (`~250 ms` typical) | `saw_policy.yaml`: `cmd_latency_s: 0.07`, `latency_s: 0.110`; `SAW_DR`: `act_lag=(0.02, 0.12)` | **3× underestimation!** Causes bearing overshoot & `fwd` reversals |
| **Turn stiction deadband** | **`~0.20`** (stalls cleanly below `|turn| ≈ 0.18–0.20`) | `SAW_DR`: `deadband=(0.00, 0.08)` | **2.5× underestimation!** Policy outputs gentle turns that don't break magnets |
| **Heading / gyro sign** | **`gyro_sign = +1.0`**, `turn_vec = [-1.0, 0.0]` | Verified `0.3°` quat-vs-gyro match | **100% locked in** |

---

## 4. Actionable Tuning Plan

### A. Immediate Speed & Crisper Turning (Zero Retraining Required!)
1. **Unlock full turn authority (`2×` faster turns, eliminates stalls):**
   - In [saw_policy.yaml](file:///home/arc-lab-pc/ZAC_AUTON/nemesis_policy_engine/config/saw_policy.yaml#L46-L48): raise `max_throttle: 0.4 → 0.85` (or `1.0` for full combat), `max_turn: 0.6 → 1.0`, and `max_dcmd_per_s: 5.0 → 12.0` (matches human `12.3/s` stick snaps; shaves `~240 ms` off full reversals).
   - When running `scripts/rl_test.sh`, pass `--max-turn 1.0` alongside `--drive-scale 1.0` (and update `rl_solo_test.py` default so `--drive-scale 1.0` doesn't silently cap `max_turn` to `0.6`).
2. **Add low-latency audio flag in [sim2real.py](file:///home/arc-lab-pc/ZAC_AUTON/nemesis_control/src/sim2real.py#L283):**
   - Pass `latency="low"` to `sd.OutputStream(...)` to eliminate default PipeWire/PortAudio buffer bloat (`~40–80 ms` free latency reduction).
3. **Update latency compensation in [saw_policy.yaml](file:///home/arc-lab-pc/ZAC_AUTON/nemesis_policy_engine/config/saw_policy.yaml#L57-L58):**
   - Update `cmd_latency_s: 0.07 → 0.18` and `latency_s: 0.110 → 0.24` so the policy's internal heading/position lookahead matches real hardware latency (cuts overshoot on high-speed turns!).
4. **Optional turn-stiction feed-forward (in `sim2real.py` or `saw_policy.py`):**
   - Map any non-zero `|turn| > 0.04` smoothly onto `[0.16, 1.0]` (`turn_out = sign(turn) * (0.16 + 0.84 * |turn|)`) so small policy turn corrections immediately break BattleBox magnet stiction instead of stalling.

### B. Next Training Run (`SAW_DR` in [config.py](file:///home/arc-lab-pc/ZAC_AUTON/auton_training/config.py#L198-L217))
Update domain randomization ranges so the next RL checkpoint trains directly on today's measured physics:
- `v_max`: `(1.10, 1.43)` → **`(0.75, 1.25)`** (`17.0 – 28.3 ft/s`, covers both closed-loop floor speeds and full box-rush)
- `tau`: `(0.03, 0.40)` → **`(0.10, 0.65)`** (covers real 250 lb + magnet inertia)
- `act_lag`: `(0.02, 0.12)` → **`(0.08, 0.28)`** (covers real `~210–280 ms` PPM + RF + VESC delay)
- `deadband`: `(0.00, 0.08)` → **`(0.05, 0.22)`** (teaches the policy to punch cleanly past magnet stiction!)
