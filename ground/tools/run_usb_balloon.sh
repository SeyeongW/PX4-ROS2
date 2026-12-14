#!/usr/bin/env bash
# Current USB source. Optional Pi execution still requires a separate UI START.
set -euo pipefail
BALLOON_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
launch_error() {
  if [[ -f "$BALLOON_ROOT/tools/launch_error.py" ]]; then
    /usr/bin/python3 "$BALLOON_ROOT/tools/launch_error.py" "$1" || printf '%s\n' "$1" >&2
  else
    printf '%s\n' "$1" >&2
  fi
}
# Reuse the package directory as a lock, independently of the simulation lock.
exec {usb_preview_lock}< "$BALLOON_ROOT/balloon_locator"
flock -n "$usb_preview_lock" || { launch_error 'Camera preview is already running in this workspace. 이미 열린 풍선 관제 창을 사용하세요.'; exit 75; }
set +u
source /opt/ros/humble/setup.bash
set -u
export PYTHONPATH="$BALLOON_ROOT/balloon_locator:$BALLOON_ROOT/support/jol_perception:$BALLOON_ROOT/..${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export ROS_DOMAIN_ID="${BALLOON_USB_DOMAIN_ID:-187}"
. "$BALLOON_ROOT/tools/local_video_transport.bash"
export LIBGL_ALWAYS_SOFTWARE=1
export QT_X11_NO_MITSHM=1
exec "${BALLOON_PYTHON:-python3}" -m balloon_locator.usb_balloon_tracker "$@"
