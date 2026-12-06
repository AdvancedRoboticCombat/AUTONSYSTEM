#!/usr/bin/env bash
# Master verification suite for Nemesis (software, sensors, camera, RC/PPM, ROS, floor).
#
# Usage:
#   scripts/check_all.sh --offline   No hardware needed (default):
#                                      * scripts/test.sh (env, deps, frontend, dashboard, pipeline)
#                                      * test_detection_isolation.py & test_failsafes.py (if present)
#                                      * camera_settings.json, intrinsics, arena_homography.json & YOLO CUDA
#                                      * Radiomaster SDL2, sim2real.py PPM waveform & tread_calibration.json
#                                      * saw_policy.yaml, SIM2REAL/settings.yaml & keep_out consistency
#                                      * auton_training/eval/deploy_check.py smoke check
#   scripts/check_all.sh --bench     Robot on blocks + sensors connected (includes --offline):
#                                      * live LoRa/ROS IMU Hz, jitter, bias & flags check
#                                      * live GigE camera FPS, exposure, undistort & YOLO latency
#                                      * live Radiomaster RC center drift + neutral PPM audio stream
#                                      * ROS 2 workspace & live topic health check
#   scripts/check_all.sh --floor     Full pre-fight readiness check (includes --bench):
#                                      * strict floor homography presence, reprojection, bounds & y_down match
#                                      * pre-fight safety/config audit & calibration artifact verification
#
# Optional modifiers:
#   --fast              Skip slow deploy_check.py simulation step in --offline
#   --hardware-only     In --bench or --floor, skip the --offline test suite (run hardware/floor checks only)
#   --ros               Use ROS /nemesis/imu for IMU check instead of opening USB serial directly
#   --require-ros-live  Fail ROS topic check if autonomy stack is not currently running
#   --skip-test-sh      Skip scripts/test.sh (useful if running standalone checks)
#   -h | --help         Show this help

set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

show_help() {
    sed -n '2,27p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

MODE="offline"
FAST=0
HARDWARE_ONLY=0
USE_ROS_IMU=0
REQUIRE_ROS_LIVE=0
SKIP_TEST_SH=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --offline)          MODE="offline" ;;
        --bench)            MODE="bench" ;;
        --floor)            MODE="floor" ;;
        --fast)             FAST=1 ;;
        --hardware-only)    HARDWARE_ONLY=1 ;;
        --ros)              USE_ROS_IMU=1 ;;
        --require-ros-live) REQUIRE_ROS_LIVE=1 ;;
        --skip-test-sh)     SKIP_TEST_SH=1 ;;
        -h|--help)          show_help; exit 0 ;;
        *)                  echo "ERROR: Unknown option: $1 (see --help)" >&2; exit 1 ;;
    esac
    shift
done

source "$SCRIPT_DIR/_common.sh"
set +e

if [[ -t 1 ]]; then
    BOLD=$'\033[1m'; CYAN=$'\033[36m'; GREEN=$'\033[32m'
    YELLOW=$'\033[33m'; RED=$'\033[31m'; DIM=$'\033[2m'; RESET=$'\033[0m'
else
    BOLD=""; CYAN=""; GREEN=""; YELLOW=""; RED=""; DIM=""; RESET=""
fi

CHECK_NAMES=()
CHECK_STATUS=()
CHECK_ELAPSED=()
PASS_COUNT=0
WARN_COUNT=0
SKIP_COUNT=0
FAIL_COUNT=0

record_result() {
    local name="$1" status="$2" elapsed="$3"
    CHECK_NAMES+=("$name")
    CHECK_STATUS+=("$status")
    CHECK_ELAPSED+=("$elapsed")
    case "$status" in
        PASS) PASS_COUNT=$((PASS_COUNT + 1)) ;;
        WARN) WARN_COUNT=$((WARN_COUNT + 1)) ;;
        SKIP) SKIP_COUNT=$((SKIP_COUNT + 1)) ;;
        FAIL) FAIL_COUNT=$((FAIL_COUNT + 1)) ;;
    esac
}

run_check() {
    local name="$1"; shift
    echo
    echo "${BOLD}${CYAN}=== [$name] ===${RESET}"
    local t0 t1 rc elapsed
    t0=$(date +%s)
    "$@"
    rc=$?
    t1=$(date +%s)
    elapsed="$((t1 - t0))s"
    if [[ $rc -eq 0 ]]; then
        echo "${GREEN}--- PASS: $name ($elapsed)${RESET}"
        record_result "$name" "PASS" "$elapsed"
    elif [[ $rc -eq 2 ]]; then
        echo "${YELLOW}--- WARN: $name ($elapsed)${RESET}"
        record_result "$name" "WARN" "$elapsed"
    else
        echo "${RED}--- FAIL: $name ($elapsed, exit=$rc)${RESET}"
        record_result "$name" "FAIL" "$elapsed"
    fi
}

skip_check() {
    local name="$1" reason="$2"
    echo
    echo "${BOLD}${CYAN}=== [$name] ===${RESET}"
    echo "${DIM}--- SKIP: $reason${RESET}"
    record_result "$name" "SKIP" "0s"
}

check_policy_and_sim2real_configs() {
    python - <<'PY'
import json, sys
from pathlib import Path

root = Path.cwd()
policy_path = root / "nemesis_policy_engine" / "config" / "saw_policy.yaml"
sim2real_path = root / "SIM2REAL" / "settings.yaml"
arena_json_path = root / "nemesis_dashboard" / "arena_homography.json"
tread_cal_path = root / "nemesis_control" / "tread_calibration.json"
auton_dir = root / "auton_training"

def load_yaml(p: Path):
    import yaml
    data = yaml.safe_load(p.read_text()) or {}
    if isinstance(data, dict) and "/**" in data:
        return data["/**"].get("ros__parameters", {}) or {}
    return data

errs = []
warns = []

if not policy_path.is_file():
    errs.append(f"Missing {policy_path}")
    policy = {}
else:
    policy = load_yaml(policy_path)

if not sim2real_path.is_file():
    errs.append(f"Missing {sim2real_path}")
    s2r = {}
else:
    s2r = load_yaml(sim2real_path)

# Verify checkpoint exists (Home default: ppo_models/saw_v11_run1/SAW_latest.pt)
ckpt_rel = str(policy.get("checkpoint") or "") or "ppo_models/saw_v11_run1/SAW_latest.pt"
ckpt_path = Path(ckpt_rel) if Path(ckpt_rel).is_absolute() else (auton_dir / ckpt_rel)
if ckpt_path.is_file():
    print(f"  [PASS] policy checkpoint: {ckpt_path.relative_to(root)} ({ckpt_path.stat().st_size / 1e6:.1f} MB)")
else:
    errs.append(f"Policy checkpoint not found: {ckpt_path}")

# Cross-check shared parameters between saw_policy.yaml and SIM2REAL/settings.yaml
for key in ("gyro_sign", "yaw_source", "half_track_ft"):
    pv, sv = policy.get(key), s2r.get(key)
    if pv != sv:
        warns.append(f"Mismatch on '{key}': saw_policy.yaml={pv!r} vs SIM2REAL/settings.yaml={sv!r}")
    else:
        print(f"  [PASS] shared param {key}: {pv!r}")

# Cross-check painted keep_out box counts across saw_policy.yaml, SIM2REAL/settings.yaml, and arena_homography.json
pol_ko = len(policy.get("keep_out") or [])
s2r_ko = len(s2r.get("keep_out") or [])
ar_ko = None
if arena_json_path.is_file():
    try:
        ar_ko = len((json.loads(arena_json_path.read_text()) or {}).get("keep_out") or [])
    except Exception as exc:
        warns.append(f"Could not read keep_out from {arena_json_path.name}: {exc}")
if pol_ko != s2r_ko or (ar_ko is not None and ar_ko != pol_ko):
    warns.append(
        f"keep_out box count mismatch: saw_policy.yaml={pol_ko}, "
        f"SIM2REAL/settings.yaml={s2r_ko}, arena_homography.json={ar_ko}"
    )
else:
    print(f"  [PASS] keep_out boxes synced: {pol_ko} box(es) across saw_policy.yaml, settings.yaml & arena_homography.json")

# Check tread_calibration.json presence
if tread_cal_path.is_file():
    try:
        tcal = json.loads(tread_cal_path.read_text())
        print(
            f"  [PASS] tread_calibration.json: mode={tcal.get('mode')}, "
            f"fwd={tcal.get('fwd_vec')}, turn={tcal.get('turn_vec')}, "
            f"turn_rate_rps={tcal.get('turn_rate_rps')}"
        )
    except Exception as exc:
        errs.append(f"Invalid {tread_cal_path.name}: {exc}")
else:
    warns.append(f"Missing {tread_cal_path.relative_to(root)} (run scripts/self_calibrate.sh)")

# Check enum ranges
if policy.get("units") not in ("ft", "m"):
    errs.append(f"Invalid saw_policy units={policy.get('units')!r}")
if policy.get("origin") not in ("corner", "center"):
    errs.append(f"Invalid saw_policy origin={policy.get('origin')!r}")
if policy.get("yaw_source") not in ("orientation", "gyro"):
    errs.append(f"Invalid saw_policy yaw_source={policy.get('yaw_source')!r}")
if policy.get("gyro_sign") not in (1.0, -1.0, 1, -1):
    errs.append(f"Invalid saw_policy gyro_sign={policy.get('gyro_sign')!r} (expected 1.0 or -1.0)")

# Cross-check latest saved IMU calibration report if present
imu_cal = root / "logs" / "imu_calibration.json"
if imu_cal.is_file():
    try:
        cal = json.loads(imu_cal.read_text())
        rec = cal.get("recommendations") or {}
        if rec.get("gyro_sign_verified") and rec.get("gyro_sign") is not None:
            if float(policy.get("gyro_sign", 1.0)) != float(rec["gyro_sign"]):
                warns.append(
                    f"logs/imu_calibration.json measured gyro_sign={rec['gyro_sign']}, "
                    f"but saw_policy.yaml has gyro_sign={policy.get('gyro_sign')}"
                )
            else:
                print(f"  [PASS] imu_calibration.json gyro_sign={rec['gyro_sign']} matches saw_policy.yaml")
    except Exception as exc:
        warns.append(f"Could not parse {imu_cal}: {exc}")

for w in warns:
    print(f"  [WARN] {w}")
for e in errs:
    print(f"  [FAIL] {e}")

if errs:
    sys.exit(1)
if warns:
    sys.exit(2)
sys.exit(0)
PY
}

check_ros_nodes_and_topics() {
    python - "$REQUIRE_ROS_LIVE" <<'PY'
import shutil, subprocess, sys
from pathlib import Path

require_live = sys.argv[1] == "1"
root = Path.cwd()
required_pkgs = [
    "nemesis_control",
    "nemesis_policy_engine",
    "nemesis_gazebo",
    "nemesis_tracking",
    "radiomaster_reader",
]
missing_pkgs = [p for p in required_pkgs if not (root / "install" / p).is_dir()]
if missing_pkgs:
    print(f"  [FAIL] ROS packages not built in install/: {missing_pkgs} (run scripts/build.sh)")
    sys.exit(1)
print(f"  [PASS] All {len(required_pkgs)} ROS packages built in install/")

if not shutil.which("ros2"):
    print("  [FAIL] ros2 CLI not found in PATH")
    sys.exit(1)

try:
    nodes_out = subprocess.run(["ros2", "node", "list"], capture_output=True, text=True, timeout=6)
    topics_out = subprocess.run(["ros2", "topic", "list"], capture_output=True, text=True, timeout=6)
except subprocess.TimeoutExpired:
    print("  [WARN] ros2 daemon query timed out")
    sys.exit(1 if require_live else 2)

nodes = [l.strip() for l in nodes_out.stdout.splitlines() if l.strip()]
topics = set(l.strip() for l in topics_out.stdout.splitlines() if l.strip())
expected_topics = [
    "/nemesis/imu",
    "/radiomaster/channels",
    "/policy/channels",
    "/control/channels",
    "/nemesis/override",
    "/nemesis/centroid",
    "/opponent/centroid",
]
active_expected = [t for t in expected_topics if t in topics]
print(f"  Active ROS nodes ({len(nodes)}): {', '.join(nodes) if nodes else '(none running)'}")
print(f"  Active Nemesis topics ({len(active_expected)}/{len(expected_topics)}): {', '.join(active_expected) or '(none)'}")

if not nodes:
    if require_live:
        print("  [FAIL] No ROS nodes running (--require-ros-live set). Start scripts/all.sh or scripts/autonomy.sh.")
        sys.exit(1)
    print("  [PASS] Workspace built cleanly (autonomy stack not currently running; pass --require-ros-live when stack is up).")
    sys.exit(0)

missing_topics = [t for t in expected_topics if t not in topics]
if missing_topics:
    print(f"  [WARN] Stack is running but topics missing: {missing_topics}")
    sys.exit(1 if require_live else 2)
print("  [PASS] All expected autonomy topics are present on the ROS graph.")
sys.exit(0)
PY
}

check_floor_readiness_audit() {
    python - <<'PY'
import sys
from pathlib import Path

root = Path.cwd()
errors = []
warnings = []

# 1. Built ROS workspace & dashboard frontend
if not (root / "install" / "setup.bash").is_file():
    errors.append("ROS workspace not built: install/setup.bash missing (run scripts/build.sh)")
else:
    print("  [PASS] ROS install/setup.bash present")

dist_index = root / "nemesis_dashboard" / "dist" / "index.html"
if not dist_index.is_file():
    errors.append("Dashboard frontend not built: nemesis_dashboard/dist/index.html missing")
else:
    print("  [PASS] Dashboard frontend built (nemesis_dashboard/dist/index.html)")

# 2. Pre-fight settings audit from saw_policy.yaml
import yaml
policy_path = root / "nemesis_policy_engine" / "config" / "saw_policy.yaml"
raw = yaml.safe_load(policy_path.read_text()) or {}
p = raw.get("/**", {}).get("ros__parameters", {})

print("\n  Pre-Fight Policy Summary (nemesis_policy_engine/config/saw_policy.yaml):")
keys = [
    "checkpoint", "weapon_enabled", "max_throttle", "max_turn", "max_dcmd_per_s",
    "units", "origin", "y_down", "arena_width_ft", "arena_height_ft",
    "initial_heading", "yaw_source", "gyro_sign",
    "own_stale_s", "imu_stale_s", "opp_stale_s", "override_timeout_s",
    "soft_margin_ft", "hard_margin_ft", "opponent_kind", "swings", "fight_seconds",
]
for k in keys:
    v = p.get(k)
    if k == "checkpoint" and not v:
        v = "(default: ppo_models/saw_v11_run1/SAW_latest.pt)"
    print(f"    {k:20s}: {v}")
print(f"    {'keep_out_boxes':20s}: {len(p.get('keep_out') or [])}")

# Sanity checks for arena bounds & SafetyShield caps
aw, ah = float(p.get("arena_width_ft", 0.0)), float(p.get("arena_height_ft", 0.0))
if (aw < 0 or ah < 0) or aw > 48.0 or ah > 48.0:
    errors.append(f"Invalid arena_width_ft/arena_height_ft: {aw} x {ah} (must be 0 for BattleBox or 1..48 ft)")
max_thr = float(p.get("max_throttle", p.get("drive_scale", 0.4)))
max_trn = float(p.get("max_turn", 0.6))
if not (0.0 < max_thr <= 1.0):
    errors.append(f"max_throttle out of (0, 1]: {max_thr}")
if not (0.0 < max_trn <= 1.0):
    errors.append(f"max_turn out of (0, 1]: {max_trn}")
own_stale = float(p.get("own_stale_s", p.get("stale_s", 0.5)))
if own_stale <= 0.0 or own_stale > 3.0:
    warnings.append(f"Unusual own_stale_s={own_stale}s (recommended 0.3..1.5s)")
if bool(p.get("weapon_enabled", False)):
    warnings.append("weapon_enabled is TRUE in saw_policy.yaml — confirm arena is clear and blade/arm mapping verified!")

for w in warnings:
    print(f"  [WARN] {w}")
for e in errors:
    print(f"  [FAIL] {e}")

if errors:
    sys.exit(1)
if warnings:
    sys.exit(2)
sys.exit(0)
PY
}

# ============================================================================
# Run selected verification suite
# ============================================================================
echo "${BOLD}${CYAN}======================================================================"
echo "  NEMESIS MASTER VERIFICATION SUITE  (mode: --$MODE)"
echo "======================================================================${RESET}"

# --- Phase 1: Offline Software & Config Checks ---
if [[ $HARDWARE_ONLY -eq 0 ]]; then
    if [[ $SKIP_TEST_SH -eq 1 ]]; then
        skip_check "scripts/test.sh" "skipped via --skip-test-sh"
    else
        run_check "scripts/test.sh (env/deps/frontend/dashboard/pipeline)" "$SCRIPT_DIR/test.sh"
    fi

    # Optional test_detection_isolation.py (owned by another subsystem if present)
    DET_ISO=""
    for cand in \
        "$ROOT/test_detection_isolation.py" \
        "$ROOT/scripts/tools/test_detection_isolation.py" \
        "$ROOT/nemesis_dashboard/test_detection_isolation.py" \
        "$ROOT/nemesis_policy_engine/test/test_detection_isolation.py" \
        "$ROOT/auton_training/eval/test_detection_isolation.py"; do
        if [[ -f $cand ]]; then
            DET_ISO="$cand"
            break
        fi
    done
    if [[ -n $DET_ISO ]]; then
        run_check "detection isolation test" python "$DET_ISO"
    else
        skip_check "detection isolation test" "test_detection_isolation.py not present"
    fi

    if [[ -f "$ROOT/scripts/tools/test_failsafes.py" ]]; then
        run_check "failsafe unit tests (test_failsafes.py)" python "$ROOT/scripts/tools/test_failsafes.py"
    else
        skip_check "failsafe unit tests (test_failsafes.py)" "scripts/tools/test_failsafes.py not present"
    fi

    run_check "camera settings, intrinsics, homography & YOLO" \
        python scripts/tools/camera_homography_check.py --offline

    run_check "Radiomaster SDL2, PPM waveform & tread cal" \
        python scripts/tools/rc_ppm_check.py --offline

    run_check "policy, SIM2REAL & calibration consistency" check_policy_and_sim2real_configs

    if [[ $FAST -eq 1 ]]; then
        skip_check "policy deploy_check.py" "skipped via --fast"
    elif [[ -f $ROOT/auton_training/eval/deploy_check.py ]]; then
        echo "${DIM}(Running 1 short 15s sim-vs-pilot parity check; pass --fast to skip)${RESET}"
        run_check "policy deploy_check.py (sim vs pilot)" \
            python auton_training/eval/deploy_check.py --fights 1 --seconds 15
    else
        skip_check "policy deploy_check.py" "auton_training/eval/deploy_check.py not found"
    fi
fi

# --- Phase 2: Bench Hardware Checks (--bench and --floor) ---
if [[ $MODE == "bench" || $MODE == "floor" ]]; then
    IMU_ARGS=(--seconds 4)
    if [[ $USE_ROS_IMU -eq 1 ]]; then
        IMU_ARGS+=(--ros)
    fi
    run_check "live IMU telemetry & stationary noise" \
        python scripts/tools/imu_calibrate.py "${IMU_ARGS[@]}"

    run_check "live GigE camera, exposure, undistort & YOLO" \
        python scripts/tools/camera_homography_check.py --live --live-only --seconds 4

    run_check "live Radiomaster RC & neutral PPM audio stream" \
        python scripts/tools/rc_ppm_check.py --live --live-only --quick --audio-test

    run_check "ROS 2 workspace & topic graph" check_ros_nodes_and_topics
fi

# --- Phase 3: Floor / Pre-Fight Readiness Checks (--floor only) ---
if [[ $MODE == "floor" ]]; then
    run_check "floor homography presence, bounds & y_down" \
        python scripts/tools/camera_homography_check.py --offline --no-yolo-bench --require-floor-homography

    run_check "pre-fight config & safety audit" check_floor_readiness_audit
fi

# ============================================================================
# Summary Table
# ============================================================================
echo
echo "${BOLD}${CYAN}======================================================================"
echo "  VERIFICATION SUMMARY  (mode: --$MODE)"
echo "======================================================================${RESET}"
for i in "${!CHECK_NAMES[@]}"; do
    st="${CHECK_STATUS[$i]}"
    nm="${CHECK_NAMES[$i]}"
    el="${CHECK_ELAPSED[$i]}"
    case "$st" in
        PASS) col="$GREEN" ;;
        WARN) col="$YELLOW" ;;
        SKIP) col="$DIM" ;;
        FAIL) col="$RED" ;;
    esac
    printf "  %s[%-4s]%s  %-52s %6s\n" "$col" "$st" "$RESET" "$nm" "$el"
done
echo "----------------------------------------------------------------------"
echo "  PASS=$PASS_COUNT  WARN=$WARN_COUNT  SKIP=$SKIP_COUNT  FAIL=$FAIL_COUNT"
echo "======================================================================"

if [[ $FAIL_COUNT -gt 0 ]]; then
    echo "${RED}${BOLD}CHECK SUITE FAILED ($FAIL_COUNT failure(s)).${RESET}"
    exit 1
elif [[ $WARN_COUNT -gt 0 ]]; then
    echo "${YELLOW}${BOLD}CHECK SUITE PASSED WITH WARNINGS ($WARN_COUNT warning(s)).${RESET}"
    exit 0
else
    echo "${GREEN}${BOLD}ALL CHECKS PASSED.${RESET}"
    exit 0
fi
