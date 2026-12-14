#!/usr/bin/env bash
# A8 Ethernet station. Preview is the default; motion requires --mode=track.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONFIG_FILE="${CONFIG_FILE:-${ROOT_DIR}/balloon_locator/config/balloon_locator.yaml}"
MODE=preview
WITH_BRIDGE=0
CHECK_ONLY=0
WITH_VIEW=1
for arg in "$@"; do
  case "$arg" in
    --mode=*) MODE="${arg#*=}" ;;
    --with-bridge) WITH_BRIDGE=1 ;;
    --check) CHECK_ONLY=1 ;;
    --no-view) WITH_VIEW=0 ;;
    --config=*)
      CONFIG_FILE="${arg#*=}"
      [[ -n "$CONFIG_FILE" ]] || { echo '--config requires a file path.' >&2; exit 2; }
      ;;
    --help|-h)
      echo "Usage: $0 [--mode=preview|track|locate] [--config=PATH] [--check] [--no-view] [--with-bridge]"
      echo 'preview: raw video/detection only; track: explicit gimbal motion; locate: telemetry + calibrated coordinates, no motion.'
      echo '--check validates current source/configuration offline, without a build or device access.'
      echo 'BALLOON_PYTHON selects one Python for checks, UI and nodes (default: ~/.venvs/balloon/bin/python if installed, otherwise python3).'
      exit 0 ;;
    *) echo "Unknown argument: $arg (use --help)" >&2; exit 2 ;;
  esac
done
case "$MODE" in preview|track|locate) ;; *) echo "Unknown mode: $MODE" >&2; exit 2 ;; esac
if [[ "$WITH_BRIDGE" -eq 1 && "$MODE" == preview ]]; then
  echo '--with-bridge requires --mode=locate or --mode=track and calibrated coordinates.' >&2
  exit 2
fi
PYTHON_BIN="${BALLOON_PYTHON-$HOME/.venvs/balloon/bin/python}"
if [[ -z "${BALLOON_PYTHON+x}" && ! -x "$PYTHON_BIN" ]]; then PYTHON_BIN=python3; fi
PYTHON_BIN="$(command -v -- "$PYTHON_BIN")" && [[ -x "$PYTHON_BIN" ]] || {
  echo "BALLOON_PYTHON must name an executable Python: ${BALLOON_PYTHON:-python3}" >&2
  exit 2
}
export BALLOON_PYTHON="$PYTHON_BIN"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${ROOT_DIR}/balloon_locator:${ROOT_DIR}/support/jol_perception:${ROOT_DIR}/..${PYTHONPATH:+:$PYTHONPATH}"
CHECK_ARGS=(--config "$CONFIG_FILE" --mode "$MODE")
[[ "$WITH_BRIDGE" -eq 0 ]] || CHECK_ARGS+=(--bridge)
"$PYTHON_BIN" -m balloon_locator.hardware_check "${CHECK_ARGS[@]}"
[[ "$CHECK_ONLY" -eq 0 ]] || exit 0

# Share the USB preview lock: the same package must not own two camera/control stacks.
exec {station_lock}< "${ROOT_DIR}/balloon_locator"
flock -n "$station_lock" || { echo 'Another camera station is running. Close it first.' >&2; exit 75; }
set +u
source /opt/ros/humble/setup.bash
set -u
[[ -f "${ROOT_DIR}/install/local_setup.bash" ]] || {
  echo "Build first: cd ${ROOT_DIR} && ./tools/build_workspace.sh" >&2
  exit 1
}
set +u
source "${ROOT_DIR}/install/local_setup.bash"
set -u
ROS_CLI="$(command -v ros2)"
prefix="$("$PYTHON_BIN" "$ROS_CLI" pkg prefix balloon_locator)"
[[ "$prefix" == "${ROOT_DIR}/install/"* ]] || {
  echo "Wrong overlay for balloon_locator: $prefix. Rebuild this workspace." >&2
  exit 1
}
export PYTHONPATH="${ROOT_DIR}/balloon_locator:${ROOT_DIR}/support/jol_perception:${ROOT_DIR}/..${PYTHONPATH:+:$PYTHONPATH}"
export ROS_DOMAIN_ID="${BALLOON_HARDWARE_DOMAIN_ID:-189}" ROS_LOCALHOST_ONLY=1
RUNTIME="$(mktemp -d "${XDG_RUNTIME_DIR:-/tmp}/balloon_hardware_XXXXXXXX")"
export ROS_LOG_DIR="$RUNTIME/ros" XDG_CACHE_HOME="$RUNTIME/cache"
PIDS=()
cleanup() {
  local status=$?
  trap - INT TERM EXIT
  local deadline alive signal
  for signal in INT TERM KILL; do
    for pid in "${PIDS[@]}"; do kill -"$signal" -- "-$pid" 2>/dev/null || true; done
    [[ "$signal" != KILL ]] || break
    deadline=$((SECONDS + 3))
    while (( SECONDS < deadline )); do
      alive=0
      for pid in "${PIDS[@]}"; do kill -0 -- "-$pid" 2>/dev/null && alive=1; done
      [[ "$alive" -eq 1 ]] || break
      sleep .05
    done
  done
  for pid in "${PIDS[@]}"; do wait "$pid" 2>/dev/null || true; done
  rm -rf -- "$RUNTIME"
  return "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
start() { setsid "$@" & PIDS+=("$!"); }
if [[ "$WITH_VIEW" -eq 1 ]]; then
  TOPIC_CONFIG="$("$PYTHON_BIN" -c 'import sys; from balloon_locator.hardware_check import load_parameters; p = load_parameters(sys.argv[1]); print(p["siyi_camera_node"].get("image_topic", "/camera/image_raw")); print(p["balloon_detector_node"].get("aiming_topic", "/balloon/aiming_target")); print(p["siyi_camera_node"].get("preview_topic", "/camera/preview"))' "$CONFIG_FILE")"
  mapfile -t GROUND_TOPICS <<< "$TOPIC_CONFIG"
  start "$PYTHON_BIN" -m balloon_locator.hardware_ui --mode ethernet --image-topic "${GROUND_TOPICS[0]}" --aiming-topic "${GROUND_TOPICS[1]}" --preview-topic "${GROUND_TOPICS[2]:-/camera/preview}"
fi
if [[ "$WITH_BRIDGE" -eq 1 ]]; then
  start "$PYTHON_BIN" -m balloon_locator.mavlink_bridge_node --ros-args --params-file "$CONFIG_FILE"
fi
start "$PYTHON_BIN" "$ROS_CLI" launch "${ROOT_DIR}/balloon_locator/launch/ground_station.launch.py" \
  config:="$CONFIG_FILE" mode:="$MODE"
# A closed viewer or failed bridge must not leave the camera/control station behind.
wait -n "${PIDS[@]}"
