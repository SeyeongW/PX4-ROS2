#!/usr/bin/env bash
# Native tailsitter Gazebo/PX4 preset; reuse the private-runtime simulation launcher.
set -euo pipefail
sim_script="$(readlink -f -- "${BASH_SOURCE[0]}")"
sim_root="$(cd -- "$(dirname -- "$sim_script")/.." && pwd)"
# Offline log review ends here, before ROS or the simulator can start.
if [[ ${1:-} == check ]]; then
  shift
  export PYTHONPATH="$sim_root/support/jol_perception${PYTHONPATH:+:$PYTHONPATH}"
  exec python3 -B "$sim_root/balloon_locator/balloon_locator/sim_landing_review.py" "$@"
fi
if [[ ${1:-} == stadium || ${1:-} == replay ]]; then
    scratch="$(mktemp -d)"
    [[ $scratch == /* ]] || scratch="$PWD/$scratch"
    trap 'rm -rf -- "$scratch"' EXIT
    export TMPDIR="$scratch" XDG_CACHE_HOME="$scratch/cache" XDG_CONFIG_HOME="$scratch/config"
    if [[ $1 == stadium ]]; then
      case "$#:${2-}" in
        1:) view='-99 0 7 0 0.147 0' ;;
        2:setup) view='-5.4 39.7 4.72 0 0.534 0.479' ;;
        2:overview) view='-75 -193 174 0 0.727 1.216' ;;
        2:top) view='0 0 234 0 1.5707 1.5708' ;;
        *) echo '사용법: balloon-sim stadium [setup|overview|top]' >&2; exit 2 ;;
      esac
      cd "$sim_root/balloon_locator/worlds/cju_stadium"
      sed "s/VIEWPOINT/$view/" stadium.world.in > "$scratch/venue.world"
      export XAUTHORITY="${XAUTHORITY:-$HOME/.Xauthority}" HOME="$scratch"
      export GAZEBO_MODEL_DATABASE_URI='' GAZEBO_IP=127.0.0.1 GAZEBO_MASTER_URI=http://127.0.0.1:11345
      # Gazebo Classic shuts its own client and server down on INT, not TERM.
      stop_stadium() {
        trap '' HUP INT TERM
        kill -INT "$viewer" 2>/dev/null || true
        wait "$viewer" || true
        exit "$1"
      }
      setsid env --default-signal=INT unshare --user --map-current-user --keep-caps --net \
        bash -ec 'ip link set lo up; exec gazebo -u "$1"' stadium "$scratch/venue.world" &
      viewer=$!
      trap 'stop_stadium 129' HUP
      trap 'stop_stadium 130' INT
      trap 'stop_stadium 143' TERM
      wait "$viewer"
      exit 0
    fi
    if [[ $# != 1 ]]; then
      echo '사용법: balloon-sim replay' >&2
      exit 2
    fi
    cd -- "$sim_root/balloon_locator"
    export XDG_RUNTIME_DIR="$scratch"
    export QT_QPA_PLATFORM=offscreen PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
    unset PYTEST_ADDOPTS PYTEST_PLUGINS PYTHONOPTIMIZE QT_PLUGIN_PATH QT_QPA_PLATFORM_PLUGIN_PATH QT_QPA_PLATFORMTHEME
    echo '관제 화면 모의 재생 · 실측 집계 기반 합성 입력 · 비행 미검증'
    python3 -B -m pytest -q -s -p no:cacheprovider --tb=short test/test_station_replay.py
    exit 0
fi
# Use the same local Python and weights for both kinds of simulation.
yolo_python="${BALLOON_YOLO_PYTHON:-$HOME/.venvs/balloon/bin/python}"
yolo_device=cpu
batch_rois=false
if [[ -z "${BALLOON_YOLO_PYTHON:-}" && -x "$HOME/.venvs/balloon-cu128/bin/python" ]]; then
  yolo_python="$HOME/.venvs/balloon-cu128/bin/python"
  yolo_device=0
  batch_rois=true
fi
yolo_model="${BALLOON_YOLO_MODEL:-$HOME/balloon/best.pt}"
if [[ ${1:-} == camera ]]; then
  shift
  export BALLOON_PYTHON="$yolo_python"
  exec "$sim_root/tools/run_sensor_sim.sh" --image-only --model "$yolo_model" --device "$yolo_device" "$@"
fi
recovery=false
if [[ ${1:-} == recovery ]]; then recovery=true; shift; fi
preset=(random_target:=false target_range:=28.773778458048 target_height:=10
        target_azimuth:=-90 sway_amplitude:=0.5 coarse_range_experiment:=true)
experimental=true
show_help=false
distance_preset=''
seed=''
launch_args=()
ros_options=()
for argument in "$@"; do
  # 로그 조회와 영상 전용 옵션이 임무 실행기로 넘어가지 않게 한다.
  option=${argument%%=*}
  case "${option#--}" in
    check|replay|recovery) echo "사용법: balloon-sim ${option#--}" >&2; exit 2 ;;
    stadium|camera|balloon-diameter-m|profile|empty|headless|seconds)
      echo '영상 시험은 balloon-sim camera 뒤에 옵션을 입력하세요.' >&2
      exit 2 ;;
  esac
  if "$recovery"; then
    case "$argument" in
      --near|--mc|px4_binary:=*|px4_root:=*|physics_profile_path:=*|experimental_tailsitter:=*|aircraft_type:=*|mode:=*)
        echo "후방 천이 비교 설정과 함께 사용할 수 없습니다. $argument" >&2
        exit 2 ;;
    esac
  fi
  case "$argument" in
    --help|-h) show_help=true ;;
    --near|--far)
      if [[ -n "$distance_preset" && "$distance_preset" != "$argument" ]]; then
        echo '--near와 --far는 함께 사용할 수 없습니다.' >&2
        exit 2
      fi
      distance_preset="$argument"
      if [[ "$argument" == --near ]]; then
        experimental=false
        preset=(random_target:=true target_seed:=2124 sway_amplitude:=0 coarse_range_experiment:=false)
      else
        preset=(random_target:=false target_range:=49.368642246384 target_height:=10
                target_azimuth:=-90 sway_amplitude:=0.5 coarse_range_experiment:=true)
      fi ;;
    --mc) experimental=false ;;
    --show-args|--show-arguments|-s) ros_options+=("$argument") ;;
    target_seed:=*) seed="$argument"; launch_args+=("$argument") ;;
    *) launch_args+=("$argument") ;;
  esac
done
if "$show_help"; then
  cat <<'HELP'
사용법: run_balloon_sim.sh [--near|--far] [--mc] [이름:=값 ...]
  balloon-sim replay   기종·GPS 누락·재연결 관제 검사 (장비·비행 없이)
  balloon-sim stadium [setup|overview|top]  청주대 종합운동장 · 3m 배치도 · 사선 전경 · 평면
  balloon-sim check 파일.ulg [임무폴더 ...]   기존 SITL 착륙·임무 기록 대조
  balloon-sim recovery    테일시터 후방 천이 상승 억제 비교용 SITL
  balloon-sim camera [--stadium] [--seconds 60] [--headless] [--empty] [--balloon-diameter-m 0.20] [--profile usb|sim]
    고정 카메라 영상만 검사. 사선거리 30m, 기본 지름 20cm. --stadium은 운동장 배경, --empty는 풍선 제외.
  기본: 중앙정렬 시 명목 사선거리30m.
  --far: 중앙정렬 시 명목 사선거리50m, 풍선 약6.7px.
    두 조건 모두 높이10m, 좌우±0.5m/3초 흔들림, 저신뢰 좌표 실험.
  --near: 기존 MC·3m 이륙, seed2124, 사선거리 약7.84m, 정지 풍선·표준 좌표 기준.
    근거리 탐지·경로 검사 조건이며 --far와 함께 쓸 수 없습니다.
  공통: A8 명목1080p, YOLO+OpenCV. 무작위 배치 인수는 반경50m·높이5~20m.
  UI에서 탐색→락·경로→발사. 실물 I/O·자동 녹화 없음. 기본 출력은 종료 시 삭제.
  기본 기체: 2kg STL/PACER PX4 native 테일시터 시험. --mc는 기존 MC 모델.
  30m는 카메라부터 표식까지의 사선거리입니다. 테일시터 기본 경로는 검사면 뒤로 160m가 더 필요합니다.
  비접촉 모의 검사면 통과와 출구 정지·귀환을 종료 기록에서 별도로 확인하세요.
예: run_balloon_sim.sh
    run_balloon_sim.sh --near
    run_balloon_sim.sh --mc
    run_balloon_sim.sh random_target:=true target_seed:= sway_amplitude:=0.5
    run_balloon_sim.sh yolo_device:=cpu yolo_batch_rois:=false
프리셋 옵션은 인수 사이에도 쓸 수 있습니다. 명시한 ROS launch 인수가 프리셋보다 우선하며,
같은 이름은 마지막 값이 적용됩니다. --near에서 native 전환을 명시하면 경로는 미검증입니다.
random_target:=true에서 빈 target_seed는 매번 새 배치입니다.
--show-args는 ROS launch의 선언 인수/기본값을 표시하며 적용된 프리셋 검증이 아닙니다.
경로 환경변수: BALLOON_PX4_ROOT, BALLOON_PX4_PLUGIN_DIR, BALLOON_PX4_AERO_PLUGIN_DIR,
               BALLOON_YOLO_PYTHON, BALLOON_YOLO_MODEL (명시값 우선).
HELP
  exit 0
fi
# Keep runtime_paths.py's workspace defaults; fall back to the existing local build.
if [[ -z "${BALLOON_PX4_ROOT:-}" && ! -d "$sim_root/external/PX4-Autopilot" && -d "$HOME/PX4-Autopilot" ]]; then
  export BALLOON_PX4_ROOT="$HOME/PX4-Autopilot"
fi
px4_root="${BALLOON_PX4_ROOT:-$sim_root/external/PX4-Autopilot}"
if "$recovery"; then
  candidate="$sim_root/build/balloon_recovery"
  imu="$sim_root/build/balloon_imu"
  if [[ -n ${BALLOON_PX4_BINARY:-} || ! "$candidate/px4" -ef "$px4_root" ||
        ! "$imu/px4" -ef "$px4_root" || ! -f "$imu/plugins/libgazebo_mavlink_interface.so" ||
        ! -x "$candidate/bin/px4" || ! -r "$candidate/profile.json" ]]; then
    echo "후방 천이 비교용 SITL과 IMU 빌드를 확인하세요. BALLOON_PX4_BINARY 지정은 지원하지 않습니다." >&2
    exit 2
  fi
  export BALLOON_PX4_ROOT="$(realpath -- "$px4_root")"
  launch_args+=("px4_root:=$BALLOON_PX4_ROOT" "px4_binary:=$candidate/bin/px4" "physics_profile_path:=$candidate/profile.json")
fi
local_plugins="$HOME/ros2_rm/standalone/fixed_path_demo/.runtime_px4/gazebo_plugins"
if [[ -z "${BALLOON_PX4_PLUGIN_DIR:-}" && ! -d "$px4_root/build/balloon_gazebo_classic" && -d "$local_plugins" ]]; then
  export BALLOON_PX4_PLUGIN_DIR="$local_plugins"
fi
aero_plugins="${BALLOON_PX4_AERO_PLUGIN_DIR:-${BALLOON_PX4_PLUGIN_DIR:-$px4_root/build/balloon_gazebo_classic}}"
reference_plugins="$HOME/ros2_nub/build/tailsitter_plugins_reference"
if [[ -z "${BALLOON_PX4_AERO_PLUGIN_DIR:-}" && ! -f "$aero_plugins/libgazebo_airspeed_plugin.so" && -f "$reference_plugins/libgazebo_airspeed_plugin.so" ]]; then
  aero_plugins="$reference_plugins"
fi
arguments=( \
  mode:=mission aircraft_type:=stl_pacer_quad "experimental_tailsitter:=$experimental" \
  target_radius:=50 \
  target_height_min:=5 target_height_max:=20 patrol_mode:=true \
  "${preset[@]}" sway_period:=3 camera_profile:=a8_mini_1080p \
  detector_backend:=yolo_opencv "detector_python:=$yolo_python" \
  "yolo_model_path:=$yolo_model" yolo_class_id:=0 \
  "yolo_device:=$yolo_device" "yolo_batch_rois:=$batch_rois" yolo_acquisition_tiles:=true \
  "px4_aero_plugin_dir:=$aero_plugins" rviz:=false "${launch_args[@]}")
# Humble rejects empty CLI values. Clearing seed removes earlier seeds so the
# launch file's empty default selects a fresh placement; other overrides stay ordered.
command=("$sim_root/tools/run_gazebo.sh")
for argument in "${arguments[@]}"; do
  if [[ "$argument" == target_seed:= || ( "$seed" == target_seed:= && "$argument" == target_seed:=* ) ]]; then
    continue
  fi
  command+=("$argument")
done
# Humble's positional argument parser requires these options after launch values.
exec "${command[@]}" "${ros_options[@]}"
