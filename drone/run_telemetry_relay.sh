#!/usr/bin/env bash
# Run locally on the Pi console; no SSH or background flight process.
#   bash drone/run_telemetry_relay.sh --fc-device ... --radio-device ...      # run now
#   sudo bash drone/run_telemetry_relay.sh --install-service --fc-device ... --radio-device ...
#       # start the same relay at every boot (systemd); it retries until the FC/RF are connected
#   sudo bash drone/run_telemetry_relay.sh --uninstall-service
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SERVICE=/etc/systemd/system/balloon-relay.service

if [[ "${1:-}" == --install-service || "${1:-}" == --uninstall-service ]]; then
  [[ $EUID -eq 0 ]] || { echo "sudo로 실행하세요." >&2; exit 1; }
  if [[ $1 == --uninstall-service ]]; then
    systemctl disable --now balloon-relay.service 2>/dev/null || true
    rm -f "$SERVICE"; systemctl daemon-reload; echo "부팅 자동 시작 해제"; exit 0
  fi
  shift
  user="${SUDO_USER:?sudo로 일반 사용자 계정에서 실행하세요}"
  [[ " $* " == *" --radio-device "* ]] || { echo "--radio-device 필요 (/dev/serial/by-id/... 권장)" >&2; exit 1; }
  # A missing device is fine at install time (the relay waits for it), but flag a likely typo.
  for path in "$@"; do
    [[ $path != /dev/* || -e $path ]] || echo "주의: 지금 없는 장치 $path (연결될 때까지 재시도)" >&2
  done
  cat > "$SERVICE" <<EOF
[Unit]
Description=Balloon FC <-> RF MAVLink relay (Pi)
After=systemd-udev-settle.service
StartLimitIntervalSec=0

[Service]
User=$user
SupplementaryGroups=dialout
ExecStart=/bin/bash $(printf '%q' "$repo_root/drone/run_telemetry_relay.sh")$(printf ' %q' "$@")
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload
  systemctl enable --now balloon-relay.service
  echo "설치 완료: 부팅 시 자동 시작. 상태: systemctl status balloon-relay  로그: journalctl -u balloon-relay -f"
  exit 0
fi

export PYTHONPATH="$repo_root/ground/balloon_locator:$repo_root/ground/support/jol_perception:$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
# Keep retrying every 3 s until the FC and RF ports are there (and after they drop out).
[[ " $* " == *" --retry-sec "* ]] || set -- --retry-sec 3 "$@"
exec python3 -m balloon_locator.station_relay "$@"
