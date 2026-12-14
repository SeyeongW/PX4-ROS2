#!/usr/bin/env bash
# Local-only simulation. Never starts SIYI hardware nodes or onboard flight scripts.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# Native PX4 uses shared /tmp sockets even in separate network namespaces.
# Lock the existing project directory; no persistent lock file is necessary.
exec {simulation_lock}< .
flock -n "$simulation_lock" || { echo 'Balloon simulation is already running in this workspace.' >&2; exit 75; }
source /opt/ros/humble/setup.bash
install_root="$(realpath -m "${BALLOON_INSTALL_ROOT:-$PWD/install}")"
[[ -f "$install_root/local_setup.bash" ]] || { echo 'Build first: ./tools/build_workspace.sh' >&2; exit 1; }
source "$install_root/local_setup.bash"
export BALLOON_WORKSPACE_ROOT="$PWD"
for package in jol_sim jol_perception balloon_locator; do
  prefix="$(ros2 pkg prefix "$package")"
  [[ "$prefix" == "$install_root/"* ]] || { echo "Wrong overlay for $package: $prefix. Rebuild this workspace." >&2; exit 1; }
done
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-73}"
BALLOON_ROOT="$PWD"
launch_error() { printf '%s\n' "$1" >&2; }
. "$BALLOON_ROOT/tools/local_video_transport.bash"
# The private SITL network keeps its own localhost restriction with any profile.
export ROS_LOCALHOST_ONLY=1 GAZEBO_IP=127.0.0.1
export GAZEBO_MASTER_URI="${GAZEBO_MASTER_URI:-http://127.0.0.1:11373}" GAZEBO_MODEL_DATABASE_URI=""
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "${JOL_NVIDIA:-1}" == 1 ]] && command -v nvidia-smi >/dev/null 2>&1; then
  export __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia
fi
if [[ "${1:-}" == --exec ]]; then
  shift
  [[ $# -gt 0 ]] || { echo '--exec requires a command' >&2; exit 2; }
  exec unshare --user --map-current-user --keep-caps --net bash -c 'ip link set lo up && exec "$@"' balloon-check "$@"
fi
exec unshare --user --map-current-user --keep-caps --net bash -c 'ip link set lo up && exec python3 - "$@"' balloon-sim "$@" <<'PY'
import os,re,signal,subprocess,sys,tempfile,time
from pathlib import Path
requested=[0]
def request_shutdown(signum,frame):requested[0]=signum
for signum in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):signal.signal(signum,request_shutdown)
def group_running(group):
    # Linux is already required by unshare. Ignore adopted zombies, which hold no files.
    for stat in Path('/proc').glob('[0-9]*/stat'):
        try:
            fields=stat.read_text().rsplit(') ',1)[1].split()
            if fields[0]!='Z' and int(fields[2])==group:return True
        except (OSError,ValueError,IndexError):pass
    return False
with tempfile.TemporaryDirectory(prefix='px4_balloon_') as temporary:
    print('Private simulation runtime (removed on exit): '+temporary,flush=True)
    env=dict(os.environ,BALLOON_RUNTIME_DIR=temporary,TMPDIR=temporary,ROS_LOG_DIR=temporary+'/ros_log')
    command=['ros2','launch','--noninteractive','balloon_locator','gazebo.launch.py',*sys.argv[1:]]
    process=subprocess.Popen(command,env=env,start_new_session=True)
    try:
        while process.poll() is None and not requested[0]:time.sleep(.1)
    finally:
        # Noninteractive ROS launch forwards SIGINT to its children. Signalling
        # their entire group first interrupts node cleanup a second time.
        if requested[0] and process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:process.wait(timeout=12)
            except subprocess.TimeoutExpired:pass
        # Still clean up descendants after a parent crash or timeout.
        for signum,grace in ((signal.SIGINT,15),(signal.SIGTERM,5),(signal.SIGKILL,2)):
            if not group_running(process.pid):break
            try:os.killpg(process.pid,signum)
            except ProcessLookupError:break
            deadline=time.monotonic()+grace
            while time.monotonic()<deadline:
                process.poll()
                if not group_running(process.pid):break
                time.sleep(.05)
            if not group_running(process.pid):break
        process.wait()
    code=128+requested[0] if requested[0] else process.returncode
    # Inspect only this invocation's temporary logs, after the writers have stopped.
    # Humble can return zero for a child crash during shutdown. Keep launch
    # arguments private and preserve a requested interrupt or existing failure.
    crash=re.compile(r'^\d+(?:\.\d+)? \[ERROR\] \[([\w.-]+)\]: process has died '
                     r'\[pid \d+, exit code (-?\d+),')
    for path in Path(env['ROS_LOG_DIR']).glob('*/launch.log'):
        try:
            with path.open(errors='replace') as lines:
                for line in lines:
                    match=crash.match(line)
                    if match and int(match[2]) not in (0,-signal.SIGINT,-signal.SIGTERM,-signal.SIGHUP):
                        print(f'SITL 비정상 종료 · {match[1]} ({match[2]})',file=sys.stderr,flush=True)
                        code=code or 1
        except OSError:
            print('SITL 프로세스 종료 기록을 읽을 수 없습니다.',file=sys.stderr)
    logs=sorted(Path(temporary).glob('px4_rootfs_*/log/*/*.ulg'))
    mission=Path(temporary)/'mission'
    if any((mission/name).is_file() for name in ('report.json','telemetry.jsonl','events.json')):
        logs.append(mission)
    if logs and not group_running(process.pid):
        print('SITL 종료 기록 검토 · 모드 진입 기준',flush=True)
        try:
            result=subprocess.run([sys.executable,'-B','balloon_locator/balloon_locator/sim_landing_review.py',
                                   *logs],timeout=20)
            if result.returncode:
                print('종료 기록에 확인이 필요한 항목이 있습니다.',flush=True)
        except (OSError,subprocess.TimeoutExpired) as exc:
            print(f'종료 기록 판정 불가 · {exc}',flush=True)
raise SystemExit(code)
PY
