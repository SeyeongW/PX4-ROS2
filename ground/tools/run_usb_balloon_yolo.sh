#!/usr/bin/env bash
# Local trained model; reuse the existing USB capture, lock and observation UI.
set -euo pipefail
BALLOON_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
launch_error() {
  if [[ -f "$BALLOON_ROOT/tools/launch_error.py" ]]; then
    /usr/bin/python3 "$BALLOON_ROOT/tools/launch_error.py" "$1" || printf '%s\n' "$1" >&2
  else
    printf '%s\n' "$1" >&2
  fi
}
yolo_python="${BALLOON_YOLO_PYTHON:-$HOME/.venvs/balloon/bin/python}"
inference_defaults=(--yolo-device cpu)
if [[ -z "${BALLOON_YOLO_PYTHON:-}" && -x "$HOME/.venvs/balloon-cu128/bin/python" ]]; then
  yolo_python="$HOME/.venvs/balloon-cu128/bin/python"
  inference_defaults=(--yolo-device 0 --yolo-batch-rois)
fi
yolo_model="${BALLOON_YOLO_MODEL:-$HOME/balloon/best.pt}"
[[ -x "$yolo_python" ]] || { launch_error "YOLO Python is not executable: $yolo_python"; exit 2; }
help_only=false
for argument in "$@"; do
  [[ "$argument" == --help || "$argument" == -h ]] && help_only=true
done
if [[ "$help_only" == false && ! -f "$yolo_model" ]]; then
  launch_error "Local YOLO model was not found: $yolo_model"
  exit 2
fi
export BALLOON_PYTHON="$yolo_python"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-$HOME/balloon/.ultralytics}"
export YOLO_AUTOINSTALL=False
export YOLO_OFFLINE=True
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
if [[ ${1:-} == view ]]; then
  shift
  export PYTHONPATH="$BALLOON_ROOT/balloon_locator${PYTHONPATH:+:$PYTHONPATH}"
  exec "$yolo_python" -B -m balloon_locator.zoom_review \
    --model "$yolo_model" --device "${inference_defaults[1]}" "$@"
fi
exec "$BALLOON_ROOT/tools/run_usb_balloon.sh" \
  --detector-backend yolo_opencv --yolo-model-path "$yolo_model" \
  --yolo-class-id 0 "${inference_defaults[@]}" "$@"
