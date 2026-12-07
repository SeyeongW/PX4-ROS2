#!/usr/bin/env bash
# Run locally on the Pi console; no SSH or background flight process.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$repo_root/ground/balloon_locator:$repo_root/ground/support/jol_perception:$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
exec python3 -m balloon_locator.station_relay "$@"
