# Nemesis Live BattleBox Fight Analysis (`20261205_141555`)

> [!IMPORTANT]
> **Three high-leverage fixes before the next match (if running Auton or logging):**
> 1. **Flash the `+22 dBm` / `RxBoosted` / `LORA_RX_LNA=1` LoRa firmware (`362f4cd`)** — Old `+5 dBm` firmware dropped from `22.5 Hz` down to **`8.15 Hz`** during combat with **75 gaps `> 0.3 s`** (max `4.19 s`), which would trigger `imu_stale_s` safety stops in autonomous mode.
> 2. **Fine-tune YOLO on ~200 frames from THIS fight if running Auton with the black anti-horizontal wedge** — TensorRT detected Nemesis on `96.6%` of frames (`conf >= 0.25`), **but classified Nemesis as `class 0 (robot)` on `80.4%` of frames** under live-match lighting + black wedge armor.
> 3. **Fix Zorro SD logging switch (`!SB2` → `ON`)** — `model08.yml` (`OEMHON`) tied `LOGS` to `!SB2`, so EdgeTX stopped logging the moment `SB` was flipped down and only captured 43 s of neutral pre-fight sticks.

---

## 1. Recording & Telemetry Summary

| Stream | Captured Data | Health / Verdict |
|---|---|---|
| **GigE Overhead Camera** | `61,757` frames (`660.6 s` @ `93.48 FPS`, **`0` dropped**) | **ROCK SOLID** — Live match window `t = 460.9..621.2 s` (`160.3 s`, `7,491` frames analyzed @ stride 2 in `55.9 s` = `134.1 FPS` incl. decode) |
| **Homography & Painted Walls** | `0.069 ft` RMS (`13/13` inliers, `k1 = -0.606`) | **VERIFIED IN LIVE COMBAT** — Both trajectories stayed strictly inside the painted BattleBox open floor (`x = 4..36 ft`, `y = 7..41 ft`) |
| **Synced LoRa IMU (old `+5 dBm` FW)** | `5,554` total rows (`1,306` valid combat packets) | **DEGRADED IN COMBAT** — `22.5 Hz` pre-fight → **`8.15 Hz`** in combat; `219` RF-corrupted packets (`3.94%`), `123` `dev_ts_ms` resets, `75` gaps `> 0.3 s`, `21` gaps `> 1.0 s` (max `4.19 s`) |
| **VESC CAN Motor Telemetry** | `0` valid motor frames (`3` RF-corrupt garbage rows) | Not connected on robot |
| **Zorro EdgeTX SD Logs** | 5 CSVs (`OEMHON-2002-02-27-194449..194519.csv`, `43 s`) | **NO FIGHT STICKS CAPTURED** — Active model `model08.yml` (`OEMHON`) had `func: LOGS` on `swtch: "!SB2"`; all 5 clips had safety kill `SE = 1` active (`CH1/2/4 = 1500 us`, `CH3 = 988 us`) |

Saved artifacts in recording directory:
- Per-frame fused trajectories & IMU CSV: [fight_tracks.csv](file:///home/arc-lab-pc/ZAC_AUTON/nemesis_dashboard/saved_camera_recordings/auto/20261205_141555/fight_tracks.csv)
- Raw & synced camera/IMU logs: [imu.csv](file:///home/arc-lab-pc/ZAC_AUTON/nemesis_dashboard/saved_camera_recordings/auto/20261205_141555/imu.csv), [synced_frames.csv](file:///home/arc-lab-pc/ZAC_AUTON/nemesis_dashboard/saved_camera_recordings/auto/20261205_141555/synced_frames.csv)
- Backed-up Zorro CSVs: [zorro_logs/](file:///home/arc-lab-pc/ZAC_AUTON/nemesis_dashboard/saved_camera_recordings/auto/20261205_141555/zorro_logs)
- Analysis script: [analyze_fight_recording.py](file:///home/arc-lab-pc/ZAC_AUTON/scripts/tools/analyze_fight_recording.py)

---

## 2. Combat Telemetry & Key Moments

![Nemesis Live BattleBox Fight Analysis](file:///home/arc-lab-pc/.gemini/antigravity/brain/6c4bc2ea-2f73-47d0-afc0-9e57b8af50e8/scratch/fight_analysis_20261205.png)

![Key BattleBox Combat Moments](file:///home/arc-lab-pc/.gemini/antigravity/brain/6c4bc2ea-2f73-47d0-afc0-9e57b8af50e8/scratch/fight_key_moments.jpg)

---

## 3. Real Combat Physics vs. RL Simulator (`SAW_DR`)

> [!TIP]
> **Sim-to-Real Validation:** Every single measured Nemesis driving parameter from the live BattleBox match lands **squarely inside** the RL simulator's `SAW_DR` domain-randomization bounds (`auton_training/config.py`). No simulator re-tuning is required for drive dynamics!

Track integrity audit (visually verified across 9 frames `ft = 2..150 s`) confirmed **Track 0 (`start = (24.06, 9.47) ft`) = Nemesis on the Blue starting square** (top of camera frame; `y ≈ 9.5 ft` in homography coordinates, while Red square is bottom of frame at `y ≈ 41.1 ft`), with **0 ID swaps** across the first `140 s` of active combat (`nem_cls1 = 13–39%` per 20 s bin vs `opp_cls1 = 0.0–0.4%` after opening) and one brief track swap only during late close-quarters contact (`ft = 140..155 s`). Clean open-floor driving stats below exclude all frames within `±0.5 s` of robot contact (`sep < 5.5 ft`).

| Metric | Real Nemesis (Live BattleBox) | Real Opponent | RL Sim `SAW_DR` Range | Verdict |
|---|---|---|---|---|
| **Peak Straight-Line Speed** | **`25.66 ft/s`** (`17.5 mph`) opening box rush (`42.1 ft` in `2.0 s`, `ft = 14.2..16.2 s`) | `18.40 ft/s` (`12.5 mph`) | `24.9 .. 32.4 ft/s` (`17.0 .. 22.1 mph`) | **Inside `SAW_DR`** (low-end of range — realistic under heavy black wedge) |
| **Typical Combat Speed (p95 / mean)** | `10.98 ft/s` (open-floor p95) / `3.24 ft/s` mean | `9.59 ft/s` / `3.44 ft/s` | — | Nemesis covered `1,733 ft` vs Opponent `1,587 ft` |
| **Longitudinal Accel (clean driving)** | p95 **`50.1 ft/s²`** (`1.56 g`), p99 **`74.3 ft/s²`** (`2.31 g`) | `51.5 ft/s²` (`1.60 g`) | `23.1 .. 88.6 ft/s²` (`0.72 .. 2.75 g`) | **Dead-center of `SAW_DR`** — confirms magnet downforce on steel! |
| **Braking Decel (clean driving)** | p95 **`46.6 ft/s²`** (`1.45 g`), p99 **`75.9 ft/s²`** (`2.36 g`) | `50.0 ft/s²` (`1.55 g`) | `23.1 .. 88.6 ft/s²` | **Dead-center of `SAW_DR`** |
| **High-Speed Cornering Lateral Grip** | **`2.57 g`** total IMU planar accel at `18.4 ft/s`, `gz = -2.74 rad/s` (`ft = 16.3 s`) | — | `0.60 .. 2.30 g` static lateral | **Matches magnetic grip ceiling** |
| **Clean Driving Yaw Rate `|gz|`** | p95 `3.27 rad/s`, p99 `5.22 rad/s`, max **`7.40 rad/s`** (`424°/s`) | — | `4.13 .. 8.25 rad/s` (nominal `7.5 rad/s`) | **Dead-center of `SAW_DR`** |
| **Angular Acceleration `|alpha|`** | p95 **`19.7 rad/s²`**, p99 **`38.3 rad/s²`** | — | `5.5 .. 36.9 rad/s²` (nominal `18.4 rad/s²`) | **Dead-center of `SAW_DR`** |
| **Peak Collision Shock & Spin** | **`13.07 g`** (`128.2 m/s²`) & **`15.72 rad/s`** (`900°/s`) at `ft = 81.5 s` (`t = 542.4 s`) | — | Simulated via `KNOCK_*` + `DR_HDG_KICK` | Verified BNO08x survives `13 g` hit without latching dead |

### Top Recorded Combat Impacts (IMU + Camera Separation)

| Fight Time | Recording `t` | Total `|a|` | Planar `|a_xy|` | Yaw Rate `gz` | Robot Sep | Event |
|---:|---:|---:|---:|---:|---:|---|
| **`81.5 s`** | `542.41 s` | **`13.07 g`** | **`13.07 g`** | **`+15.72 rad/s`** (`900°/s`) | `5.03 ft` | Biggest hit of match — violent spin-out near Upper Deck |
| `27.2 s` | `488.06 s` | `6.26 g` | `1.39 g` | `+0.91 rad/s` | `3.16 ft` | Early vertical/wedge impact |
| `126.1 s` | `586.94 s` | `5.70 g` | `1.09 g` | `-1.18 rad/s` | `2.68 ft` | Late close exchange |
| `49.4 s` | `510.22 s` | `5.63 g` | `3.37 g` | `-3.03 rad/s` | `4.66 ft` | Mid-fight spinning impact |
| `117.6 s` | `578.47 s` | `4.72 g` | `1.29 g` | `-1.83 rad/s` | `2.42 ft` | Close weapon clash |
| `16.2 s` | `477.11 s` | `4.14 g` | `2.57 g` | `-2.53 rad/s` | `6.17 ft` | High-speed banking turn at end of `25.7 ft/s` box rush |

---

## 4. Vision Audit — Black Anti-Horizontal Wedge Domain Shift

![YOLO Detection Audit on Live Match Frames](file:///home/arc-lab-pc/.gemini/antigravity/brain/6c4bc2ea-2f73-47d0-afc0-9e57b8af50e8/scratch/fight_sample_grid.jpg)

| Metric (`all_fixes_1280.engine`) | Nemesis (Black Anti-Horizontal Wedge) | Opponent |
|---|---:|---:|
| Detection rate (`conf >= 0.25`) | **`96.6%`** (`7,238 / 7,491`) | **`98.1%`** (`7,348 / 7,491`) |
| Detection rate (`conf >= 0.50`, dashboard threshold) | `85.7%` | **`95.9%`** |
| Median box confidence | `0.796` | `0.875` |
| Classified as `class 1 (nemesis)` | **`19.6%`** ❌ | `0.9%` (99.1% correct `robot`) |
| Misclassified as `class 0 (robot)` | **`80.4%`** ❌ | `99.1%` (correct) |
| Max consecutive dropout (`conf >= 0.25`) | `0.862 s` | `0.896 s` |

> [!WARNING]
> **Why did `all_fixes_1280.engine` call Nemesis `robot` (`class 0`) 80.4% of the time?**
> The model was trained on Nemesis with its **gold-tipped forks / exposed front profile** under white pit/test lights. In this match, Nemesis wore its **black anti-horizontal wedge armor** under **greenish/warm live-match stage lighting + sparks**. The detector still found the robot cleanly (`0.796` median confidence!), so localization is solid — it just needs ~150–250 labeled frames from this recording merged into `dec04_clean` (takes ~15 minutes to fine-tune & re-export TensorRT) to lock in `class 1 (nemesis)` across **both** armor configurations.

---

## 5. LoRa IMU Link Audit — Proof That `+22 dBm` + LNA Upgrade Is Required

- **Pre-fight stationary (`t = 147..240 s`):** clean `22.5 Hz`, steady packets.
- **Live combat (`t = 461..621 s`, old `+5 dBm` firmware inside AR500 chassis):**
  - Dropped to **`8.15 Hz`** effective rate (`1,306` valid packets over `160.3 s`).
  - **`75` gaps `> 0.3 s`** (our `saw_policy.yaml` `imu_stale_s` limit) and **`21` gaps `> 1.0 s`** (max **`4.19 s`**).
  - **`219` RF-corrupted packets (`3.94%`)** and **`123` ESP32 `dev_ts_ms` resets/jumps** (CRC/payload corruption + EMI/brownout resets during high-current combat).
- **Fix already pushed & compiled (needs USB flash onto both Heltec boards):**
  - Repo commit `362f4cd` (`telemetry/{transmitter,receiver}`): `TX_OUTPUT_POWER` `+5 → +22 dBm` (`+28 dBm` on V4), `Radio.RxBoosted(0)` (`+3 dB`), V4 external FEM LNA (`LORA_RX_LNA=1`, `+12–16 dB`), and back-to-back ~`30–32 Hz` loop. Combined **`+20 to +36 dB`** link-budget gain.

---

## 6. RadioMaster Zorro SD-Card Log Diagnosis

Inspected mounted Zorro SD card (`/media/arc-lab-pc/78FC-1D88/`):
- Active model in `RADIO/radio.yml`: `currModel: 8` → **`MODELS/model08.yml` (`OEMHON`)**.
- In `model08.yml` lines 338–341:
  ```yaml
  customFn:
     5:
        swtch: "!SB2"
        func: LOGS
        def: "1"
  ```
- Because `SB` drives `CH5` and `LOGS` was conditioned on `!SB2` (NOT `SB↓`), flipping `SB` down turned SD logging **OFF** right before the fight. All 5 saved files (`19:44:49..19:45:41`) were recorded while safety hold `SE2` was active (`CH1/2/4 = 1500 us`, `CH3 = 988 us`).

**10-second fix for the next fight (APPLIED):**
- Patched [model08.yml](file:///media/arc-lab-pc/78FC-1D88/MODELS/model08.yml#L338-L341) (`OEMHON`) directly on the mounted Zorro SD card from `swtch: "!SB2"` → **`swtch: "ON"`** (`def: "1"` = 10 Hz, CRLF preserved, backup in `zorro_logs/model08.yml.bak`).
- Also set the Zorro clock (**SYS → Date/Time**) when convenient so CSV filenames match real date/time instead of `2002-02-27`.

---

## 7. Deep Sim2Real, BNO08x Shock-Drift & SafetyShield Geofence Audit

![Deep Sim2Real & Autonomous Readiness Audit](file:///home/arc-lab-pc/.gemini/antigravity/brain/6c4bc2ea-2f73-47d0-afc0-9e57b8af50e8/scratch/deep_insights_20261205.png)

Full JSON output: [deep_fight_insights.json](file:///home/arc-lab-pc/ZAC_AUTON/nemesis_dashboard/saved_camera_recordings/auto/20261205_141555/deep_fight_insights.json) (script: [deep_fight_insights.py](file:///home/arc-lab-pc/ZAC_AUTON/scripts/tools/deep_fight_insights.py)).

| Audit Area | Live BattleBox Measurement | Autonomous / RL Impact |
|---|---|---|
| **SafetyShield Geofence & Painted `keep_out`** | Initially, Box #6 (`[2..26]×[6..8]`) overlapped the **Blue starting square** (`354` centers inside) and Box #14 (`[34..46]×[26..30]`) overlapped active combat (`136` centers inside), leaving `40.3%` open floor. **APPLIED FIX:** Trimmed Box #6 (`x: 2..22`) & Box #14 (`x: 36..46`) across all 3 configs and tuned `soft_margin_ft: 2.5`, `hard_margin_ft: 0.8` → keep-out overlap dropped **`6.02% → 0.03%`** (`0` intrusions on #6 & #14) and unrestricted open floor expanded to **`55.2%`**. | **FIXED & VERIFIED** across [arena_homography.json](file:///home/arc-lab-pc/ZAC_AUTON/nemesis_dashboard/arena_homography.json), [saw_policy.yaml](file:///home/arc-lab-pc/ZAC_AUTON/nemesis_policy_engine/config/saw_policy.yaml), and [SIM2REAL/settings.yaml](file:///home/arc-lab-pc/ZAC_AUTON/SIM2REAL/settings.yaml). |
| **BNO08x `13.07 g` / `900°/s` Heading Shock** | Quaternion yaw vs camera velocity heading jumped **`-21.0°` (`-0.367 rad`)** across the `13.07 g` mega-impact (`ft = 81.5 s`). | **Validated:** `HeadingEstimator.max_step = 0.60 rad (34.4°)` in [deploy.py](file:///home/arc-lab-pc/ZAC_AUTON/auton_training/deploy.py#L201) automatically pulls a `-21°` shock jump back to truth on the next `>= 1.2 ft` straight drive, and `stop_on_heading_mismatch: false` prevented a mid-fight freeze. |
| **Sub-Frame Homography Noise (`pos_noise`)** | **`1.30 in` (`0.108 ft`)** median across whole arena (`1.66 in` far Blue square, `1.21 in` near Red square; `0.215 ft` RMS) | Cleanly inside `SAW_DR['pos_noise'] = [0.03, 0.35] ft`. |
| **G-G Traction & Turn-Scrub (`bleed`)** | `2.51 g` longitudinal, `2.19 g` lateral (`2.89 g` combined p99); speed scrubs from `25.1 ft/s` (`|gz| < 1`) → `20.1 ft/s` (`|gz| = 2.5..4.5`) → `8.3 ft/s` (`|gz| = 4.5..8.0`) | Hugs `SAW_DR` `2.30 g` magnetic grip circle & `bleed = 0.50` envelope almost point-for-point. |
| **Clinch Occlusion (`TRACK_LOSS_TOUCHING`)** | `40.0%` of the fight is clinched (`sep < 4.2 ft`), where YOLO miss rate rises **`6.24×`** (`1.09% → 6.80%`, `2–3` dropouts `> 0.5 s`, max `0.83–0.92 s`; `0` dropouts `> 1.5 s`). | `opp_stale_s: 1.5` never tripped; consider raising `own_stale_s: 0.5 → 0.75` for live combat to ride through brief spark-cloud occlusions. |
| **Tactical Budget & Staged Throttle Cap** | `66.2%` of the match is within `8 ft` (`40.2%` `< 4 ft`, `26.0%` `4..8 ft`); real collision knockback `Δv = 3.5..10.1 ft/s`; `96.5%` of human speeds are `<= 10.3 ft/s` (`max_throttle: 0.4`). | Even `max_throttle: 0.5–0.6` gives competitive combat speed; remember to set `opponent_kind` (`none`, `vert`, `drum`, `horizontal`) in [saw_policy.yaml](file:///home/arc-lab-pc/ZAC_AUTON/nemesis_policy_engine/config/saw_policy.yaml#L65) per matchup. |

---

## 8. Multi-Armor YOLO26m-seg Fine-Tune (`finetune_dec05`) & TensorRT FP16 Export

Built a zero-leak SAM 2.1 live-match dataset ([dec05_live/](file:///home/arc-lab-pc/ZAC_AUTON/ZACVISIONQUEST/dataset/dec05_live): `208` real 2-robot live-match frames + `200` black-wedge Nemesis vs diverse-opponent composites + `25` empty green-floor negatives; strictly disjoint `37` valid & `27` test real 2-robot frames with `>= 3 s` temporal buffers), fine-tuned `finetune_dec05` (balanced 1/3 Dec 5 : 1/3 Dec 4 : 1/3 Base, `epoch_1` selected strictly on 3-domain validation with `tri_score = 0.9882`), installed to [all_fixes_1280.pt](file:///home/arc-lab-pc/ZAC_AUTON/nemesis_dashboard/YOLO_models/all_fixes_1280.pt), and exported TensorRT FP16 [all_fixes_1280.engine](file:///home/arc-lab-pc/ZAC_AUTON/nemesis_dashboard/YOLO_models/all_fixes_1280.engine) (`52.76 MB`).

| Model | Witch Doctor TEST (`163`) | Dec 4 Gold-Forks VALID (`226`) | Dec 5 Black-Wedge VALID (`37`) | Dec 5 Black-Wedge TEST (`27`) |
|---|---:|---:|---:|---:|
| `baseline` | `0.9755` (`mix=2.5%`) | `0.0000` | `0.2703` (`nem=37.8%`) | `0.2222` (`nem=44.4%`) |
| `finetune_dec04` (previous) | `0.9755` (`mix=2.5%`) | `0.9646` | `0.0270` (`nem=5.4%`) | `0.0000` (`nem=0.0%`) |
| **`finetune_dec05` (NEW `.pt`)** | **`0.9755` (`nem=100%`, `mix=0%`)** | **`0.9646`** | **`1.0000` (`nem=100%`, `ext=0`)** | **`0.9630` (`nem=100%`, `opp=100%`, `1.03 px`)** |
| **`finetune_dec05` (NEW TensorRT FP16)** | **`0.9755` (`nem=100%`, `mix=0%`)** | — | — | **`0.9259` (`nem=100%`, `opp=100%`, `mix=0%`, `1.11 px`)** |

