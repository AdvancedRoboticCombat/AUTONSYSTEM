#!/usr/bin/env bash
# ROS autonomy nodes only (no camera, no dashboard): Kalman filter, policy
# engine, channel mux, radio reader, IMU receiver, PPM output.
# Pass -real to actually arm PPM output to the transmitter; without -real it
# runs in safe mode (no commands leave the PC).
# Other arguments are passed to the launch file, e.g.
#   scripts/autonomy.sh -real
#   scripts/autonomy.sh policy:=false plotter:=true
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"
need_build
launch_args=()
for arg in "$@"; do
    case "$arg" in
        -real|--real) launch_args+=(real:=true) ;;
        *)            launch_args+=("$arg") ;;
    esac
done
exec ros2 launch nemesis_gazebo nemesis.launch.py "${launch_args[@]}"
