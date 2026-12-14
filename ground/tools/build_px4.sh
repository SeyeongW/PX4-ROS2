#!/usr/bin/env bash
# Source-only reproducible dependency recipe. Prerequisites are documented in README.
# The normal build requires a clean pinned checkout. SITL overlays never reset it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
revision=d6f12ad1c4f70ad3230afd7d86e971421e02fef4
classic_revision=6697ab169ceab512dc706acea63df4c882662c60
imu_only=false
recovery_only=false
if [[ "${1:-}" == --recovery-only ]]; then recovery_only=true; shift; fi
if [[ "${1:-}" == --imu-only ]]; then imu_only=true; shift; fi
checkout="$(realpath -m -- "${1:-$PWD/external/PX4-Autopilot}")"
jobs="${BALLOON_BUILD_JOBS:-2}"
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || { echo 'BALLOON_BUILD_JOBS must be a positive integer' >&2; exit 2; }
if [[ ! -e "$checkout" ]]; then
  if "$imu_only" || "$recovery_only"; then echo "Existing SITL build required: $checkout" >&2; exit 1; fi
  mkdir -p "$(dirname "$checkout")"
  git clone --branch v1.17.0 --single-branch https://github.com/PX4/PX4-Autopilot.git "$checkout"
fi
[[ -d "$checkout/.git" || -f "$checkout/.git" ]] || { echo "Not a Git checkout: $checkout" >&2; exit 1; }
[[ "$(git -C "$checkout" rev-parse HEAD)" == "$revision" ]] || { echo "PX4 must be at $revision; no automatic reset performed." >&2; exit 1; }
if "$recovery_only"; then
  [[ "$imu_only" == false && -d "$checkout/build/px4_sitl_default/etc" &&
     build/balloon_imu/px4 -ef "$checkout" && -f build/balloon_imu/plugins/libgazebo_mavlink_interface.so ]] ||
    { echo 'Build the pinned SITL and its IMU bridge first' >&2; exit 1; }
  # Never modify the PX4 checkout or reuse its generated objects.
  export GIT_ALLOW_PROTOCOL=file
  unset VSCODE_PID CLION_IDE CI
  overlay="$PWD/build/balloon_recovery"
  scratch="$(mktemp -d -- "$PWD/build/.balloon-recovery.XXXXXXXX")"
  cleanup_recovery() {
    if [[ -d "$scratch/previous" && ! -e "$overlay" ]]; then
      mv -T "$scratch/previous" "$overlay" || return 1
    fi
    python3 -B -c 'import shutil,sys; shutil.rmtree(sys.argv[1])' "$scratch"
  }
  trap cleanup_recovery EXIT
  src="$scratch/px4"
  git clone -q --local --shared --no-checkout "$checkout" "$src"
  git -C "$src" checkout -q --detach "$revision"
  git -C "$checkout" submodule foreach --quiet --recursive 'printf "%s\t%s\n" "$sha1" "$displaypath"' > "$scratch/modules"
  while IFS=$'\t' read -r sha module; do
    git clone -q --local --shared --no-checkout "$checkout/$module" "$src/$module"
    git -C "$src/$module" checkout -q --detach "$sha"
  done < "$scratch/modules"
  git -C "$src" submodule --quiet init
  git -C "$src" submodule --quiet foreach --recursive 'git submodule --quiet init'
  git -C "$src" submodule status --recursive > "$scratch/revisions"
  if grep -q '^[^ ]' "$scratch/revisions"; then
    echo 'Local submodules must match the pinned PX4 revision' >&2
    exit 1
  fi
  # Offline CMake dependency supplied by the existing PX4 SITL build.
  cdr="$checkout/build/px4_sitl_default/src/modules/uxrce_dds_client/src/libmicroxrceddsclient_project-build/microcdr/src/microcdr"
  [[ -d "$cdr/.git" ]] || { echo 'Missing local SITL Micro-CDR checkout' >&2; exit 1; }
  export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0="url.file://$cdr.insteadOf" GIT_CONFIG_VALUE_0=https://github.com/eProsima/Micro-CDR.git
  patch --batch --fuzz=0 -s -d "$src" -p1 < tools/tailsitter_recovery.patch
  # Upstream POSIX timer synchronization and WorkQueue lifetime fixes.
  # Backport to the disposable SITL clone only. No fetch or firmware build.
  timer_fixes=(a74f1da74cd2faa7905fa95a703684e67a2ac585 9b62a1701de211fe8d9021f291d5668e8fb38b4e)
  for fix in "${timer_fixes[@]}"; do
    git -C "$checkout" cat-file -e "$fix^{commit}" 2>/dev/null ||
      { echo "PX4 history missing SITL timer fix $fix" >&2; exit 1; }
    git -C "$checkout" diff --no-ext-diff --no-textconv "$fix^" "$fix" | git -C "$src" apply -
  done
  build="$src/build/px4_sitl_default"
  cmake -S "$src" -B "$build" -DCONFIG=px4_sitl_default
  cmake --build "$build" --parallel "$jobs" --target px4
  # Only the private recovery clone uses PX4's magnetic field tables. Keep
  # Classic's sensor timing, rotation, noise and bias simulation intact.
  classic="$src/Tools/simulation/gazebo-classic/sitl_gazebo-classic"
  [[ "$(git -C "$classic" rev-parse HEAD)" == "$classic_revision" ]]
  cat > "$classic/src/geo_mag_declination.cpp" <<'CPP'
// Match the magnetic environment of the pinned PX4 SITL estimator.
// Gazebo Classic converts its strength lookup to gauss with a factor of .01.
#include "geo_mag_declination.h"
#include <world_magnetic_model/geo_mag_declination.h>

float get_mag_declination(float lat, float lon) { return get_mag_declination_degrees(lat, lon); }
float get_mag_inclination(float lat, float lon) { return get_mag_inclination_degrees(lat, lon); }
float get_mag_strength(float lat, float lon) { return 100.f * get_mag_strength_gauss(lat, lon); }
CPP
  cat >> "$classic/CMakeLists.txt" <<'CM'

target_include_directories(gazebo_magnetometer_plugin PRIVATE "${PX4_ROOT}/src/lib")
target_link_libraries(gazebo_magnetometer_plugin "${PX4_ROOT}/build/px4_sitl_default/src/lib/world_magnetic_model/libworld_magnetic_model.a")
set_target_properties(gazebo_magnetometer_plugin PROPERTIES BUILD_RPATH_USE_ORIGIN ON)
CM
  cmake -S "$classic" -B "$scratch/mag" -DCMAKE_BUILD_TYPE=Release -DPX4_ROOT="$src" \
    -D_MAVLINK_INCLUDE_DIR="$build/mavlink" -DBUILD_GSTREAMER_PLUGIN=ON \
    -DBUILD_ROS2_PLUGINS=OFF -DENABLE_UNIT_TESTS=OFF
  cmake --build "$scratch/mag" --parallel "$jobs" --target gazebo_magnetometer_plugin
  # Publish only a completed SITL binary with matching startup aliases and profile.
  mkdir -p "$scratch/candidate/plugins"
  cp "$scratch/mag/"{libgazebo_magnetometer_plugin,libsensor_msgs}.so "$scratch/candidate/plugins/"
  mv "$build/bin" "$scratch/candidate/"
  ln -s "$checkout" "$scratch/candidate/px4"
  python3 -B - "$scratch/candidate/profile.json" "${timer_fixes[@]}" <<'PY'
import json, sys
from pathlib import Path
profile = json.loads(Path('balloon_locator/config/stl_pacer_tailsitter.json').read_text())
wing = next(s for s in profile['aerodynamics']['surfaces'] if s['name'] == 'tailsitter_wing_pitch')
if (profile['mass_kg'], profile['air_density_kg_m3'], wing['area'], wing['cla'], wing['a0'],
        profile['px4_parameters']['FW_THR_TRIM']) != (2., 1.2041, .2, 4.8, .14, .06):
    raise SystemExit('Recovery comparison requires the matching 2 kg simulation model')
profile['data_status'] = 'SITL_ONLY_recovery_v1_unmeasured_2kg_aerodynamics'
profile['magnetic_field_model'] = 'px4_sitl'
profile['sources']['sitl_timer_fixes'] = sys.argv[2:]
profile['sources']['magnetometer'] = 'Gazebo Classic sensor with PX4 SITL magnetic field tables. No hardware calibration.'
flight = profile['flight_parameters']
flight.update(back_transition_duration_s=7.35, max_speed=16.8, restore_pretransition_height=True,
              back_transition_rate_limit_deg_s=55.)
profile['px4_parameters'].update(SENS_MAG_RATE=100., VT_B_TRANS_DUR=flight['back_transition_duration_s'],
    MPC_XY_VEL_MAX=flight['max_speed'], FW_AIRSPD_TRIM=flight['max_speed'], MPC_TILTMAX_AIR=20.,
    MC_PITCHRATE_MAX=100., FW_PSP_OFF=10., VT_FW_DIFTHR_S_P=.6, VT_ARSP_TRANS=14.)
Path(sys.argv[1]).write_text(json.dumps(profile, indent=2)+'\n')
PY
  # run_gazebo.sh holds the same lock during every simulator run.
  exec {sim_lock}< .
  flock -w 150 "$sim_lock" || { echo 'Stop the running simulation before installing' >&2; exit 1; }
  if [[ -e "$overlay" || -L "$overlay" ]]; then
    [[ ! -L "$overlay" && -L "$overlay/px4" && -x "$overlay/bin/px4" ]] &&
      grep -q '"SITL_ONLY_recovery_v1_unmeasured_2kg_aerodynamics"' "$overlay/profile.json" ||
      { echo "Unrecognized existing build: $overlay" >&2; exit 1; }
    mv -T "$overlay" "$scratch/previous"
  fi
  mv -T "$scratch/candidate" "$overlay"
  echo 'SITL 준비 완료. balloon-sim recovery'
  exit 0
fi
if ! "$imu_only"; then
  [[ -z "$(git -C "$checkout" status --porcelain --untracked-files=no)" ]] || { echo 'PX4 has working changes; use a separate clean checkout.' >&2; exit 1; }
  git -C "$checkout" submodule update --init --recursive
  make -C "$checkout" -j"$jobs" px4_sitl_default
fi
classic="$checkout/Tools/simulation/gazebo-classic/sitl_gazebo-classic"
[[ "$(git -C "$classic" rev-parse HEAD)" == "$classic_revision" ]] || { echo 'Unexpected Gazebo Classic submodule revision' >&2; exit 1; }
# Pinned classic CMake uses Qt5 unconditionally; ON supplies its Qt5 setup.
# Only the explicit physics/sensor targets below are built.
build_classic() {
  cmake -S "$1" -B "$2" -DCMAKE_BUILD_TYPE=Release \
    -D_MAVLINK_INCLUDE_DIR="$checkout/build/px4_sitl_default/mavlink" \
    -DBUILD_GSTREAMER_PLUGIN=ON -DBUILD_ROS2_PLUGINS=OFF -DENABLE_UNIT_TESTS=OFF
  cmake --build "$2" --parallel "$jobs" --target "${@:3}"
}
if ! "$imu_only"; then
  build_classic "$classic" "$checkout/build/balloon_gazebo_classic" \
    gazebo_motor_model gazebo_multirotor_base_plugin gazebo_mavlink_interface \
    gazebo_imu_plugin gazebo_magnetometer_plugin gazebo_barometer_plugin \
    gazebo_gps_plugin gazebo_groundtruth_plugin gazebo_airspeed_plugin
fi

# Build the native tailsitter's lockstep bridge from clean tracked sources.
# Keep the original PX4 tree and the stock plugin used by other models intact.
overlay="$PWD/build/balloon_imu"
mkdir -p "$overlay/source/external"
git -C "$classic" archive "$classic_revision" .gitignore CMakeLists.txt cmake include \
  src msgs package.xml scripts unit_tests | tar -xf - -C "$overlay/source"
tar -C "$classic" --exclude=.git -cf - external/OpticalFlow | tar -xf - -C "$overlay/source"
patch --batch --fuzz=0 -s -d "$overlay/source" -p1 < tools/gazebo_classic_accel.patch
build_classic "$overlay/source" "$overlay/plugins" gazebo_mavlink_interface
ln -sfnT "$checkout" "$overlay/px4"
printf 'Built lockstep SITL bridge for %s in %s\n' "$checkout" "$overlay"
