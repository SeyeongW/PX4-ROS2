#!/usr/bin/env bash
# Field UI: receive video and check links first; steering starts from the UI.
set -euo pipefail
station_script="$(readlink -f -- "${BASH_SOURCE[0]}")"
station_root="$(cd -- "$(dirname -- "$station_script")/.." && pwd)"
# Read saved reports before loading credentials or starting any device or UI.
if [[ ${1:-} == view ]]; then
  exec "$station_root/tools/run_usb_balloon_yolo.sh" "$@"
fi
if [[ ${1:-} == logs || ${1:-} == --logs ]]; then
  shift
  export PYTHONPATH="$station_root/balloon_locator${PYTHONPATH:+:$PYTHONPATH}"
  exec python3 -B -m balloon_locator.station_log_summary "$@"
fi
# Only the regular station launcher opts into compressed recordings.
export BALLOON_LOG_GZIP="${BALLOON_LOG_GZIP:-1}"
BALLOON_RECORD_COMMIT="$(git -C "$station_root" rev-parse --verify HEAD 2>/dev/null || true)"
export BALLOON_RECORD_COMMIT
# Local map credentials stay outside the repository; explicit environment wins.
map_env="${XDG_CONFIG_HOME:-$HOME/.config}/balloon-station/map.env"
if [[ -z "${VWORLD_API_KEY:-}" && -f "$map_env" ]]; then
  source "$map_env"
fi
# Desktop launches have no terminal. Keep known dependency/duplicate errors visible.
export BALLOON_LAUNCH_GUI_ERRORS="${BALLOON_LAUNCH_GUI_ERRORS:-1}"
# RF-only operation: never start the legacy SSH camera preview.
export BALLOON_ONBOARD_PREVIEW=0
# Expected airframe for the field dashboard only. Never write it to the FC.
export BALLOON_FIELD_AIRFRAME=quadtailsitter
gimbal_device="${BALLOON_GIMBAL_DEVICE:-/dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0}"
capture_size=(--width 1920 --height 1080)
# Keep the laptop reference scoped to the tracker's default USB source.
default_device=/dev/v4l/by-id/usb-MACROSILICON_USB_Video-video-index0
input_device="$default_device"
input_width="${capture_size[1]}"
input_height="${capture_size[3]}"
input_option=
profile_args=()
rough_preview_args=(--rough-path-preview --balloon-diameter-m 0.20)
profile_given=false
reference_given=false
for option in "$@"; do
  # Mirror argparse's last-value rule for both --name value and --name=value.
  if [[ -n "$input_option" ]]; then
    option="$input_option=$option"
    input_option=
  fi
  case "$option" in
    --device|--width|--height) input_option="$option" ;;
    --device=*) input_device="${option#*=}" ;;
    --width=*) input_width="${option#*=}" ;;
    --height=*) input_height="${option#*=}" ;;
    --field-profile|--field-profile=*) profile_given=true ;;
    --rough-zoom-reference|--rough-zoom-reference=*|--no-rough-zoom-reference|--no-rough-path-preview|--photo-test|--calibration-file|--calibration-file=*|--mission-context|--mission-context=*)
      reference_given=true ;;
  esac
done
if "$profile_given"; then
  capture_size=()
  rough_preview_args=()
elif [[ -n "${BALLOON_FIELD_PROFILE:-}" ]]; then
  capture_size=()
  rough_preview_args=()
  profile_args=(--field-profile "$BALLOON_FIELD_PROFILE")
fi
# One-distance preview references belong to this laptop, never to the flight profile.
reference_file="${BALLOON_ROUGH_ZOOM_REFERENCE-${XDG_CONFIG_HOME:-$HOME/.config}/balloon-station/preview_range_reference.json}"
if [[ ${#rough_preview_args[@]} -gt 0 && "$reference_given" == false && -f "$reference_file" ]]; then
  if [[ ! -v BALLOON_ROUGH_ZOOM_REFERENCE && ( "$input_device" != "$default_device" ||
        "$input_width" != "${capture_size[1]}" || "$input_height" != "${capture_size[3]}" ) ]]; then
    printf '%s\n' '카메라 장치 또는 해상도가 기본값과 달라 노트북 미리보기 참조 파일을 자동 적용하지 않습니다.' >&2
  else
    rough_preview_args+=(--rough-zoom-reference "$reference_file")
  fi
fi
exec "$station_root/tools/run_usb_balloon_yolo.sh" \
  "${capture_size[@]}" --input-fps 30 --viewer dashboard --no-mirror-view \
  --gimbal-serial "$gimbal_device" --gimbal-start-paused --max-rate 23 \
  "${rough_preview_args[@]}" "${profile_args[@]}" "$@"
