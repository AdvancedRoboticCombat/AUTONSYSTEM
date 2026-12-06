#!/usr/bin/env bash
# Streamlined robot calibration menu & CLI for Nemesis.
# Assumes Nemesis starts in the middle of the BattleBox facing the RIGHT side
# of the camera picture (arena -x = 180 deg CCW from +x).
#
# Usage:
#   scripts/calibrate.sh [--no-imu]                interactive menu (toggle IMU with 'n')
#   scripts/calibrate.sh imu [ARGS]                LoRa IMU 4s link/bias check (auto ROS/USB)
#   scripts/calibrate.sh ppm [ARGS]                Safe neutral PPM audio tone & tread_calibration.json check
#   scripts/calibrate.sh self [--no-imu] [ARGS]    Auto Tank/Arcade mixer & quick dynamics (--facing 180)
#   scripts/calibrate.sh drive [--no-imu] [MODE]   SIM2REAL physics ID (--quick | --small | --dry | --analyze [DIR])
#   scripts/calibrate.sh all [--no-imu]            Guided walkthrough: imu -> ppm -> self -> drive
#   scripts/calibrate.sh -h | --help               show this help

set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

show_help() {
    sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

# Parse global flags (--help, --no-imu) before or after the subcommand
NO_IMU=0
POS_ARGS=()
for arg in "$@"; do
    case "$arg" in
        -h|--help) show_help; exit 0 ;;
        --no-imu)  NO_IMU=1 ;;
        *)         POS_ARGS+=("$arg") ;;
    esac
done

source "$SCRIPT_DIR/_common.sh"

# Default start heading: Nemesis in the middle facing the RIGHT side of the camera picture (-x = 180 deg CCW from +x)
DEFAULT_HEADING_DEG=180

# Color helpers (only when stdout is a TTY)
if [[ -t 1 ]]; then
    BOLD=$'\033[1m'; DIM=$'\033[2m'; CYAN=$'\033[36m'; GREEN=$'\033[32m'
    YELLOW=$'\033[33m'; RED=$'\033[31m'; RESET=$'\033[0m'
else
    BOLD=""; DIM=""; CYAN=""; GREEN=""; YELLOW=""; RED=""; RESET=""
fi

banner() {
    echo
    echo "${BOLD}${CYAN}======================================================================"
    echo "  $1"
    echo "======================================================================${RESET}"
}

confirm_yes_no() {
    local prompt="$1" default="${2:-n}" reply
    if [[ ! -t 0 ]]; then
        [[ $default == y ]]
        return
    fi
    if [[ $default == y ]]; then
        read -r -p "$prompt [Y/n]: " reply || return 1
        [[ -z $reply || $reply =~ ^[Yy] ]]
    else
        read -r -p "$prompt [y/N]: " reply || return 1
        [[ $reply =~ ^[Yy] ]]
    fi
}

_is_imu_ros_running() {
    pgrep -f "telemetry_receiver_ros\.py" >/dev/null 2>&1
}

_is_dashboard_running() {
    pgrep -f "nemesis_dashboard.*main\.py|python.*main\.py.*--vision" >/dev/null 2>&1
}

cal_imu() {
    banner "1. IMU LINK & BIAS HEALTH CHECK (4s still)"
    if [[ $NO_IMU == 1 ]]; then
        echo "${YELLOW}  [no-imu mode active] Skipping IMU check (toggle with 'n' or omit --no-imu to run).${RESET}"
        return 0
    fi
    echo "  Checks 22 Hz LoRa link, zero drops, gyro bias & quaternion norm (gyro_sign=+1.0 already verified)."
    echo "  (Pass --turn-check to re-verify 90 deg CCW manually, or let 'self'/'drive' check it via PPM spins.)"

    mkdir -p "$ROOT/logs"
    local has_source_flag=0
    local pass_args=()
    for arg in "$@"; do
        case "$arg" in
            --ros|--port|--port=*) has_source_flag=1; pass_args+=("$arg") ;;
            *) pass_args+=("$arg") ;;
        esac
    done

    if [[ $has_source_flag -eq 0 ]] && _is_imu_ros_running; then
        echo "${GREEN}  [auto] ROS telemetry_receiver_ros.py is running -> reading /nemesis/imu (--ros).${RESET}"
        pass_args=(--ros "${pass_args[@]}")
    fi

    echo
    python scripts/tools/imu_calibrate.py \
        --output "$ROOT/logs/imu_calibration.json" \
        "${pass_args[@]}"
}

cal_ppm() {
    banner "2. SAFE NEUTRAL PPM & TREAD MIXER CHECK"
    echo "${YELLOW}  Safety: weapon OFF/locked, treads elevated or robot off, 3.5mm audio -> Zorro trainer.${RESET}"
    echo "  Streams safe neutral (1500/1500/1000/1500 us) for 5s and checks tread_calibration.json."
    echo
    if confirm_yes_no "Send 5s safe neutral PPM tone now?" y; then
        python scripts/tools/rc_ppm_check.py --offline --audio-test --audio-seconds 5.0 "$@"
    else
        python scripts/tools/rc_ppm_check.py --offline "$@"
    fi
}

cal_self() {
    local mode_tag=""
    local extra=()
    if [[ $NO_IMU == 1 ]]; then
        mode_tag=" | NO-IMU (camera-only)"
        extra+=(--no-imu)
    fi
    banner "3. AUTO TREAD MIXER & QUICK DYNAMICS (Facing Right = 180 deg${mode_tag})"
    echo "  1. Place Nemesis in the MIDDLE facing the RIGHT side of the camera picture."
    echo "  2. Make sure stack is up with policy off:  scripts/all.sh -real --no-policy$([[ $NO_IMU == 1 ]] && echo ' --no-imu')"
    echo "  3. Click OVERRIDE OFF in the dashboard -> flip/hold Zorro trainer switch during 5s countdown."
    echo "  4. After it saves tread_calibration.json, RESTART all.sh / sim2real.py."
    echo
    "$SCRIPT_DIR/self_calibrate.sh" "${extra[@]}" "$@"
}

cal_drive() {
    local mode_tag=""
    local imu_flag=()
    if [[ $NO_IMU == 1 ]]; then
        mode_tag=" | NO-IMU (camera-only)"
        imu_flag+=(--no-imu)
    fi
    banner "4. FULL DRIVE PHYSICS ID (SIM2REAL — Facing Right = 180 deg${mode_tag})"
    echo "  Place Nemesis in the MIDDLE facing the RIGHT side of the camera picture (weapon OFF)."
    if [[ $NO_IMU == 1 ]]; then
        echo "  NO-IMU mode: measures top speed, accel/tau, deadband, arcs, pull, bleed & camera lag (skips IMU)."
    else
        echo "  Measures: top speed, accel/tau, turn rate, angular accel, lag, gyro_sign & y_down."
    fi

    local mode="${1:-}"
    if [[ -z $mode && -t 0 ]]; then
        echo
        echo "  1) Quick real test  (5 maneuvers: still, fwd/rev 0.6, spin CCW/CW 0.6 — ~20s)"
        echo "  2) Full real test   (13 maneuvers: + 0.3/0.6 steps, arcs, 0.3/0.6/1.0 spins — ~45s)"
        echo "  3) Dry run          (simulated fake robot — nothing leaves PC)"
        echo "  4) Analyze latest   (re-run analyze.py on most recent run)"
        echo "  b) Back"
        read -r -p "Choose [1-4/b] (default 1): " choice || return 0
        case "${choice:-1}" in
            1) mode="--quick" ;;
            2) mode="--small" ;;
            3) mode="--dry" ;;
            4) mode="--analyze" ;;
            *) return 0 ;;
        esac
    else
        shift || true
    fi

    local extra_real=(--heading "$DEFAULT_HEADING_DEG" --skip-setup --analyze "${imu_flag[@]}")
    if _is_dashboard_running; then
        echo "${GREEN}  [auto] Dashboard is already running -> using --attach (make sure saw_policy_node is off!).${RESET}"
        extra_real+=(--attach)
    fi

    case "$mode" in
        --quick|--real-quick)
            "$ROOT/SIM2REAL/run.sh" -real --maneuvers quick "${extra_real[@]}" "$@"
            ;;
        --small|--real|-real|--full)
            "$ROOT/SIM2REAL/run.sh" -real --maneuvers small "${extra_real[@]}" "$@"
            ;;
        --standard)
            "$ROOT/SIM2REAL/run.sh" -real --maneuvers standard "${extra_real[@]}" "$@"
            ;;
        --dry)
            "$ROOT/SIM2REAL/run.sh" --dry --maneuvers quick --heading "$DEFAULT_HEADING_DEG" --analyze "${imu_flag[@]}" "$@"
            ;;
        --analyze)
            local target="${1:-}"
            if [[ -z $target ]]; then
                target="$(ls -1dt "$ROOT"/SIM2REAL/runs/*/ 2>/dev/null | head -n1 || true)"
            fi
            [[ -n $target && -d $target ]] || die "No SIM2REAL run folder found in SIM2REAL/runs/. Run a session first."
            echo "${BOLD}>>> Analyzing $target${RESET}"
            python "$ROOT/SIM2REAL/analyze.py" "$target" "${imu_flag[@]}"
            ;;
        *)
            die "Unknown drive option: $mode (use --quick, --small, --dry, or --analyze [DIR])"
            ;;
    esac
}

cal_all() {
    local steps=(imu ppm self drive)
    if [[ $NO_IMU == 1 ]]; then
        steps=(ppm self drive)
    fi
    banner "GUIDED ROBOT CALIBRATION WALKTHROUGH$([[ $NO_IMU == 1 ]] && echo ' (NO-IMU)')"
    echo "  Middle of BattleBox, facing RIGHT side of picture (arena -x = 180 deg)."
    echo "  Steps: ${steps[*]}"
    local step reply
    for step in "${steps[@]}"; do
        echo
        echo "${BOLD}${CYAN}--- Next step: $step ---${RESET}"
        if [[ -t 0 ]]; then
            read -r -p "Action for '$step': [r]un / [s]kip / [q]uit (default: r): " reply || break
            case "${reply:-r}" in
                q|Q) echo "Stopped walkthrough."; return 0 ;;
                s|S) echo "Skipped $step."; continue ;;
                *) ;;
            esac
        fi
        if ! "cal_${step}"; then
            echo "${RED}[ERROR] '$step' failed — stopping walkthrough before moving the robot.${RESET}"
            return 1
        fi
        if [[ $step == "self" && -t 0 ]]; then
            echo
            echo "${YELLOW}${BOLD}IMPORTANT: If self-calibration saved a new tread_calibration.json,${RESET}"
            echo "${YELLOW}${BOLD}restart all.sh / sim2real.py NOW before running 'drive'!${RESET}"
            read -r -p "Press Enter once sim2real.py / all.sh has been restarted (or Ctrl-C to stop): " _ || return 0
        fi
    done
    echo
    echo "${GREEN}${BOLD}Calibration walkthrough finished.${RESET}"
}

interactive_menu() {
    while true; do
        local imu_status
        if [[ $NO_IMU == 1 ]]; then
            imu_status="${YELLOW}IMU: OFF (camera-only)${RESET}"
        else
            imu_status="${GREEN}IMU: ON${RESET}"
        fi
        banner "NEMESIS ROBOT CALIBRATION (Middle, Facing Right = 180 deg)"
        echo "  Mode: $imu_status"
        echo
        cat <<EOF
  1) imu    LoRa IMU 4s link/bias check (gyro_sign=+1.0 already verified)
  2) ppm    Safe neutral PPM tone & tread_calibration.json check
  3) self   Auto Tank/Arcade mixer & quick dynamics (--facing 180$([[ $NO_IMU == 1 ]] && echo ' --no-imu'))
  4) drive  Full drive physics ID: speed, accel, turn, lag (--heading 180$([[ $NO_IMU == 1 ]] && echo ' --no-imu'))
  5) all    Guided walkthrough ($([[ $NO_IMU == 1 ]] && echo '2 -> 4' || echo '1 -> 4'))
  n) no-imu Toggle IMU mode (currently $([[ $NO_IMU == 1 ]] && echo 'OFF / camera-only' || echo 'ON'))
  c) check  Fast offline readiness check
  q) quit
EOF
        read -r -p "Select [1-5, n, c, q]: " choice || break
        case "$choice" in
            1|imu)        cal_imu || true ;;
            2|ppm)        cal_ppm || true ;;
            3|self)       cal_self || true ;;
            4|drive)      cal_drive || true ;;
            5|all)        cal_all || true ;;
            n|N|no-imu)   NO_IMU=$((1 - NO_IMU)) ;;
            c|C|check)    "$SCRIPT_DIR/check_all.sh" --offline --skip-test-sh --fast || true ;;
            q|Q|quit|exit) echo "Bye."; break ;;
            *)            echo "${RED}Unknown choice: $choice${RESET}" ;;
        esac
    done
}

if [[ ${#POS_ARGS[@]} -eq 0 ]]; then
    interactive_menu
    exit 0
fi

cmd="${POS_ARGS[0]}"
rest=("${POS_ARGS[@]:1}")
case "$cmd" in
    imu)   cal_imu "${rest[@]}" ;;
    ppm)   cal_ppm "${rest[@]}" ;;
    self)  cal_self "${rest[@]}" ;;
    drive) cal_drive "${rest[@]}" ;;
    all)   cal_all "${rest[@]}" ;;
    *)     die "Unknown calibration target: $cmd (expected: imu, ppm, self, drive, all)" ;;
esac
