#!/usr/bin/env bash
# Current-source camera/coordinate simulation only; no PX4 or physical device IO.
set -euo pipefail
BALLOON_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec {sensor_lock}< "$BALLOON_ROOT"
flock -n "$sensor_lock" || { echo 'Another balloon simulation is running.' >&2; exit 75; }
set +u
source /opt/ros/humble/setup.bash
set -u
export BALLOON_WORKSPACE_ROOT="$BALLOON_ROOT"
export PYTHONPATH="$BALLOON_ROOT/balloon_locator:$BALLOON_ROOT/support/jol_perception:$BALLOON_ROOT/..${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export ROS_DOMAIN_ID="${BALLOON_SENSOR_DOMAIN_ID:-188}" ROS_LOCALHOST_ONLY=1
launch_error() { printf '%s\n' "$1" >&2; }
. "$BALLOON_ROOT/tools/local_video_transport.bash"
export GAZEBO_MASTER_URI="${BALLOON_SENSOR_MASTER_URI:-http://127.0.0.1:11488}"
export GAZEBO_IP=127.0.0.1 GAZEBO_MODEL_DATABASE_URI=""
export QT_X11_NO_MITSHM=1
exec "${BALLOON_PYTHON-python3}" -m balloon_locator.sensor_sim "$@"
