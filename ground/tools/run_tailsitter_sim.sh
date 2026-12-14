#!/usr/bin/env bash
# 예전 명령도 balloon-sim과 같은 기종·카메라·실행 옵션을 쓴다.
set -euo pipefail
exec "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/run_balloon_sim.sh" "$@"
