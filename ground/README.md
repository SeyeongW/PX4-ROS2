# ground 실행 안내

지상 고정 카메라로 풍선을 관측하고 좌표를 추정하는 패키지입니다. 아래 표에서 필요한 실행
경로 하나를 선택합니다. **현재 소스의 실행 기준은 이 문서와 각 실행기의 `--help`입니다.**
과거 비행 결과는 [검증 기록](docs/validation.md)과 구분합니다.

| 목적 | 시작 명령 | 입출력과 범위 |
|---|---|---|
| 실기체 관제·연결 점검 | `./tools/run_field_station.sh` | 1080p USB 영상·GPU 탐지 → Pi RF 중계·FC 수신 점검. 순찰은 UI에서 시작 |
| USB 영상·탐지 확인 | `./tools/run_usb_balloon.sh` | 실물 영상 → 박스·픽셀. 보정 시 카메라 광학좌표; 기본 회전·비행 없음 |
| Ethernet 지상국 | `./tools/run_hardware_gcs.sh --check` 후 같은 명령에서 `--check` 제거 | 기본 영상만; `track`은 짐벌 회전, `locate`는 보정된 NED 관측을 명시적으로 선택 |
| 카메라·좌표 시뮬레이션 | `./tools/run_sensor_sim.sh` | 반경50m 원 안·높이5~20m 무작위 풍선. Gazebo 센서만, 항공기 없음 |
| MC 경로·비행 시뮬레이션 | `./tools/run_gazebo.sh` | Gazebo + PX4 SITL + MAVROS + 사용자 락/발사 UI. 실기체 I/O 없음 |

USB/Ethernet/센서 시뮬레이션은 같은 관측 UI를 재사용합니다. MC 비행 시뮬레이션은 같은
화면 구성에 시뮬레이션용 임무 조작을 연결합니다. 실물 UI의 좌표 송신 승인은 이륙 명령이 아닙니다.
`run_tailsitter_sim.sh`, `run_vision_center.sh`는 기존 호환 별칭이며 새 실행 흐름은 위 표를 사용합니다.

### 실기체 UI로 시작하기

이 노트북에서는 앱 목록의 **풍선 관제**를 열면 됩니다. 터미널에서는 다음 한 번만 실행합니다.

```bash
balloon-station
```

이 명령은 이 노트북의 `~/.local/bin/balloon-station`에서 기존 실행기를 호출합니다.
현재 실행기는 SSH를 사용하지 않습니다. Pi 중계가 미실행이면 RF 미수신을 표시하고
짐벌 영상 관제는 계속 실행합니다. 내부 영상의 SSH 미리보기도 시작하지 않습니다.
다른 PC에서는 바로가기가 자동으로 만들어지지 않습니다. 저장소 루트에서 다음 명령을
사용하거나, 이 노트북에서는 아래 절대 경로를 사용합니다. 둘 중 하나만 실행합니다.

```bash
bash ground/tools/run_field_station.sh

# 이 노트북의 절대 경로
/home/xogus/px4_ros2/.upstream/main/ground/tools/run_field_station.sh
```

카메라 HDMI→USB 영상선, 짐벌 제어용 CP2102 USB-UART, 노트북·Pi 양쪽 텔레메트리 USB를
연결합니다. RF 운용에 Wi-Fi는 필요하지 않습니다. 카메라·Pi 자체 전원도 연결합니다.
짐벌 제어 USB가 늦게 인식돼도 화면은 대기하며 같은 장치 ID로 재연결합니다.
제어선이 끊겼다 복구되면 이전 순찰·회전·줌 요청과 좌표 락·경로를 재개하지 않습니다.
새 상태 수신을 확인한 뒤 사용자가 **순찰**을 다시 누릅니다.
영상은 1920×1080/30FPS를 요청하고 기존 RTX GPU 탐지기를 사용합니다.
짐벌은 정지 상태로 시작하며 **순찰 → 좌표 락 · 5.5× → 경로 준비**를 UI에서 조작합니다.
기본 실행은 **20cm 풍선**과 A8 mini의 명목 수평 화각81°를 가정하여 현재 원본 박스·확인된
줌·신선한 짐벌 자세로 **추정 경로**를 표시합니다. 출발점은 카메라 정면 약3m·회전중심
아래 약1m의 수동값 `[3,0,-1]m`입니다. 새 실제 검출마다 좌표를 투영하고 최신 후보 하나를
100Hz로 확인합니다. 마지막 채택 **원본 좌표와의3차원 거리5m 이내** 변화는 무시하고,
5m를 넘으면 새 목표를 정수 미터로 반올림해 경로를 갱신합니다. 기준점을 작은 변화마다
옮기지 않으므로 누적 이동도 반영합니다. 원본 좌표·불확실성과 경로 중간점은 소수 정밀도를
유지합니다. 경로 생성은 최대1Hz이며5.5배 락 직후 첫 관측은 즉시 계산을 시도합니다.
경로 조건을 통과하지 못하면 최대1Hz로 재시도합니다.
100Hz는 후보 확인 주기이며 카메라·YOLO가 새 좌표100개/초를 측정한다는 뜻이 아닙니다.
이 경로는 미교정 표시용이며 Pi 경로 전송·출발 명령에 사용하지 않습니다.
`--no-rough-path-preview`로 끌 수 있습니다. 실제 **경로 준비**는 아래 현장 프로필의
교정·좌표 조건을 통과해야 하며, 수동 출발점은 FC 실측값이나 GPS 위치가 아닙니다.
카메라 아래 **풍선 지름 → 적용**에서 실제 가로폭을1~500cm 범위로 입력할 수 있습니다.
변경값은 현재 USB 세션에 적용되며, 이전 크기로 계산한 거리·고정/준비 경로는 폐기하고
변경 후 새 영상으로 다시 계산합니다. 짐벌의 표적 추적은 유지합니다. 사진 시험에서는
풍선 그림의 실제 가로폭을 입력해야 합니다. 같은 픽셀 폭에서30→20cm로 바꾸면 환산 거리는
⅔가 되지만, 이 조정이 카메라 내부 파라미터나 줌을 교정하지는 않습니다.
교정된 `--field-profile` 또는 기존 `--mission-context` 사용 중에는 좌표 추정기와 지름이
엇갈리지 않도록 UI 편집을 막고 해당 설정에서 변경합니다.
이때 지름은 현장 프로필에서 변경합니다. Pi 경로 준비·실행 중에도 지름 편집을 막습니다.

현재 노트북에는20cm 풍선·카메라 기준3.15m에서 측정한 **단일거리 임시 보정**을
`~/.config/balloon-station/preview_range_reference.json`에 둡니다. `balloon-station`은 파일이
있으면 한 번 읽어 같은 장치·1920×1080·확인된3배/5.5배의 근사 거리와 투영에 적용합니다.
다른 줌은 기존 명목 모델을 사용하고 보정 표시를 하지 않습니다. 다른 거리·렌즈 왜곡·실제 방위의
정확도를 검증한 값은 아니며 UKF/CameraInfo/FC 실행에는 쓰지 않습니다. 해상도·영상 장치를
바꿀 때는 이 참조를 그대로 쓰지 말고 `balloon-station --no-rough-zoom-reference`로 해제합니다.
명시적 파일 선택은 `--rough-zoom-reference /경로/파일.json`이며 현장 교정 프로필과 혼용하지 않습니다.
화면의 **경로 기준 거리**는 마지막 채택 관측의 카메라–풍선 직선거리이고, **경로 길이**는
드론 출발점부터의 누적 길이입니다. 5m 유지 정책 때문에 경로 기준 거리는 매 관측마다 바뀌지 않습니다.
5.5배 락 중 영상은 정상인데 표적만 2초 이상 사라지면 락과 준비 경로를 취소하고
3배로 줄여 같은 방향에서 재탐색합니다. 다시 확인하면 3배 추적을 이어가며,
5.5배 락은 사용자가 다시 요청합니다. 영상 자체의 단절·정지는 자동 복구와 구분합니다.

### Pi 중계 최초 실행 — Pi 터미널에서

저장소와 Python 의존성(`numpy`, `pyserial`, `pymavlink`)을 Pi에 준비한 뒤 저장소 루트에서 실행합니다.
현재 Pi에는 별도 release와 `balloon-relay.service`를 설치했습니다. 아래 직접 실행 명령은 다른 Pi의 최초 설정용이며, 서비스가 실행 중이면 중복 실행하지 않습니다.

```bash
# 예시 포트: 실제 FC와 RF 장치의 /dev/serial/by-id/ 경로를 우선 사용
bash drone/run_telemetry_relay.sh --fc-device /dev/ttyACM0 --radio-device /dev/ttyUSB0
```

Pi 전원이 켜지면 바로 FC·RF 중계가 시작되게 하려면 같은 인자로 한 번만 설치합니다(시스템 서비스,
로그인 불필요). FC/RF가 아직 인식되지 않았거나 연결이 끊기면 3초마다 다시 시작합니다.

```bash
sudo bash drone/run_telemetry_relay.sh --install-service --fc-device /dev/serial/by-id/<FC> --radio-device /dev/serial/by-id/<RF>
systemctl status balloon-relay        # 상태
journalctl -u balloon-relay -f        # 로그
sudo bash drone/run_telemetry_relay.sh --uninstall-service   # 해제
```

예전에 설치한 사용자 서비스(`systemctl --user ... balloon-relay.service`)가 있으면 포트가 겹치므로
먼저 `systemctl --user disable --now balloon-relay.service`로 끕니다.

FC 기본115200baud, RF 기본57600baud이며 `--fc-baud`, `--radio-baud`로 변경합니다.
FC와 RF는 서로 다른 tty여야 하고 다른 프로그램이 같은 포트를 점유하면 안 됩니다.
포트 번호가 첫 번째/두 번째라고 역할이 자동 지정되지 않습니다.
현재 Pi의 서비스는 `~/.local/share/balloon-relay/current` 소스를 사용하며 FC/RF의 by-id 경로로
고정했습니다. 기존 `~/ros2_ws/PX4-ROS2/drone` 작업은 덮어쓰지 않았습니다. 사용자 서비스 enable과
linger를 설정해 SSH 종료 후에도 동작합니다. 재부팅 후 자동 시작 설정은 적용했으나 실제 재부팅 검사는 하지 않았습니다.

```bash
# Pi 터미널: 시작/상태 확인 (현재 서비스는 이미 실행 중)
systemctl --user start balloon-relay.service
systemctl --user status balloon-relay.service
# 중계를 멈출 때
systemctl --user stop balloon-relay.service
```

최초 설치는 사용자 요청에 따라 SSH로 수행했습니다. 노트북 관제의 상태·경로·명령 통신에는 SSH를 사용하지 않습니다.

기본 중계는 FC 상태 수신·경로 수신 확인·모의 명령을 처리합니다. 시작만으로 ARM·이륙·
메시지 주기 변경을 보내지 않습니다. 사용자 RTL 요청은 별도로 FC에 전달합니다.
선택형 MC 실행은 양쪽에 같은 검증된 `--execution-config /path/execution.json`을 명시해야 하며,
RF hello의 설정 해시가 다르면 거절합니다. 노트북에서 RF로 실행 설정을 바꾸지는 않습니다.

그다음 노트북에서 `balloon-station`을 실행합니다. UI는 영상·Pi RF PING 왕복·FC heartbeat를
점검합니다. Wi-Fi·SSH·호스트 시계차 검사는 `사용 안 함`으로 표시하며 비행 준비를 보증하지 않습니다.
기체 상태창은 FC → Pi → RF 수신값이며 별도 FC 포트를 열지 않습니다.
실행 중에도 같은 포트 소유자의 상태를 재사용합니다. 수평계·배터리·모드·ARM·GPS와
**HOME 수평 직선거리·현재 MSL 고도−HOME MSL 고도**를 표시합니다. HOME은 카메라 원점과
별개이며 누적 비행거리가 아닙니다. HOME/ESC 데이터가 없으면 값을 만들어 표시하지 않습니다.
연속 수치(자세·위치·속도·HOME 거리/고도)는 새 수신값까지 0.4초 선형 보간합니다.
수신 공백에는 마지막 수치를 고정해 흐리게 표시하고 `이전`·경과시간은 툴팁에만 남깁니다. 외삽하지
않으며 보간값은 표시 전용입니다. FC 위치 유효성·경로·실행 조건에는 원본 수신값을 사용합니다.
연결·부품·수평계의 상태 표시는10초 구간마다 갱신합니다. 해당 구간에서 항목별 유효 응답이1회 이상이면
정상으로 표시하고 다음 갱신까지 유지합니다. 처음10초와 완전 미수신 구간은 수신 대기/미확인입니다.
같은 원본 MAVLink/PING을 반복 표시하거나 새 JSON에 재포장해도 다음 구간의 수신으로 세지 않습니다.
원본 관측 ID는 동등성 비교만 하며 기기간 시각 비교에 사용하지 않습니다. 숫자 수신·보간은 계속합니다.
신선한 이상·비활성·GPS no-fix는 즉시 정상 표시를 취소하며 근거는 툴팁에서 확인합니다.

관제 UI의 상태 프로세스는 `station_live_status --watch`로 한 RF 포트·nonce·FC 수신기를
계속 유지하며0.5초마다 상태를 전달합니다. 기존3초 단발 조회는 진단 명령에만 남습니다.
명령 버튼은 watch의 정상 종료·포트 반환 후 실행되며, 준비·실행·RTL 소유자가 끝나면
수신을 재개합니다. 실행 중에는 실행기 자체의 FC 상태를 재사용합니다. 10초 제한은 전체
실행시간이 아닌 프로세스 응답 감시이며, 실제 FC/Pi 단절과 별개입니다. PING 응답4초 초과나
RF I/O 오류는 원본 연결 판정에서 무효입니다. 화면은 위10초 집계 규칙을 따르며 명시 오류는 즉시 반영합니다. 숫자 보간이 통신 단절을 복구하지는 않습니다.

GPS는 FIX·위성 수·HDOP를 함께 표시합니다. FC가 GPS/HOME을 한 번도 보고하지 않았으면
Pi의 기존 FC 연결에서 `MAV_CMD_REQUEST_MESSAGE`로 개별 조회합니다. 전체10초 간격,
FC 부팅당 항목별 최대3회이며 실행·경로 업로드·RTL 중에는 조회하지 않습니다. 스트림 주기·
HOME 설정·ARM·모드는 변경하지 않습니다. 수신되지 않은 위성 수·HDOP는 `—`로 표시합니다.
배터리는 `FC 보고`·`잔량 추정`으로 표시하고 센서 상태와 원본 메시지/단위를 별도로 확인합니다.

오른쪽 상태창의 기체 그림은 기존 사용자 STL 10개를 상부 축에서40° 기울인 사선 고정 시점으로 표시합니다.
중앙 FC/Pi/RF/GPS/배터리/ESC 박스는 내부 배치의 투시 개략도이며 실측 장착 위치가 아닙니다.
FC/Pi/RF·GPS·배터리·IMU·RC·FC 출력은10초 점검 구간의 응답/health 근거가 있으면 초록,
명시된 실패는 빨강, 구간 내 미수신·미보고·비활성은 주황입니다.
P1–P4는 **도면 위치 표기**이며 FC 모터 번호가 아닙니다. 실제 번호 매핑과 개별 ESC 실측이
없으므로 모터 연결 상태를 ARM/PWM 값으로 추정하지 않습니다. 부품 목록도 실제 내부 장착 위치를
뜻하지 않습니다. 도면은 한 번 렌더링해 캐시하고 기존5Hz 수치 갱신과10초 상태 집계를 사용합니다.
실물 UI는 최대화해 열리며 최소960×700, 수평계는 최대250×180입니다. 상태 항목명13–21px·값14–23px,
HOME 숫자는 최대50px로 표시하고 행 배경을 교대로 구분합니다.
영상·XY/고도/XYZ 경로·조작 버튼은 유지하며 작은 화면의 상세 입력은 스크롤로 확인합니다.
[Mission Planner Flight Data](https://ardupilot.org/planner/docs/mission-planner-flight-data.html)의
HUD·큰 수치 표시 구성을 참고했으며, ArduPilot 연결이나 새로운 비행 명령을 추가한 것은 아닙니다.

**RTL · 복귀**는 FC의 `MAV_CMD_NAV_RETURN_TO_LAUNCH`를 요청합니다. ACK 수락과
실제 AUTO.RTL 모드 관측은 별도이며 착륙 확인은 하지 않습니다. 복귀 목적지·고도·착륙 동작은
FC의 RTL 설정을 따릅니다. 실행 중 복귀로 넘기면 이전 경로·STOP/LAND가 이를 덮어쓰지 않습니다.
자동점검·화면 시작만으로 RTL이 전송되지는 않습니다.

근사 경로의 위에서 본 2D·3D 그래프에는 **카메라 `[0,0,0]`**를 표시합니다.
그래프·표시 좌표는 **X 오른쪽·Y 정면·Z 위**이며, 수동 출발점은 **`[0,3,-1]`m**입니다.
이는 사용자가 지정한 **카메라 정면 약3m·아래 약1m**이며 실시간 기체 측정값이 아닙니다.
Pi·FC 연결 여부나 FC 상태창의 수신값으로 이 수동 출발점을 덮어쓰지 않습니다.
내부 `camera_base_z_up` 계산·JSONL 기록은 X 정면·Y 왼쪽·Z 위, 출발점 `[3,0,-1]`m를
유지하고 화면에만 `(-Y,X,Z)` 변환을 적용합니다. 보정된 World/NED 경로에는 적용하지 않습니다.
청록색 빈 원은 최근 0.5초 이내 현재 관측점, 빨간 ×는 채택된 경로 목표입니다.
5m 이내에서는 현재 관측점만 움직일 수 있으며 경로는 유지됩니다. 현재 관측이 없으면 빈 원을
숨기고 경로만 유지한다고 표시합니다. 이 구분은 새 관측을 비행 명령에 자동 반영하지 않습니다.
FC의 `LOCAL_NED` 원점과 이 카메라 원점은 같다고 가정하지 않습니다.
카메라 마커는 카메라 기준 근사 경로에만 표시하며, 실제 위치가 확정되지 않은
FC 기준 경로에 임의의 카메라 위치를 그리지 않습니다.

USB 카메라 화면은 추론 완료 시각에 맞춰 과거 프레임으로 돌아가지 않고 최신 영상을
표시합니다. 화면용 추적 박스는 같은 영상 좌표계에서 최대250ms 뒤늦게 도착한 결과까지
표시하고 `+N ms`를 붙입니다. 이 표시 허용은 거리·좌표·짐벌 제어의 관측 시각을 바꾸지 않습니다.
빈 표적 메시지·세션 변경·줌 변경은 박스를 지우며, 실제 미탐의 기존0.8초 추적 유예는 늘리지 않습니다.

지상 시험 순서는 다음과 같습니다.

1. 전원·영상·짐벌 제어 USB·양쪽 텔레메트리·FC를 연결하고 Pi 중계를 실행합니다.
2. `balloon-station`을 실행하고 영상이 움직이는지, 자동 점검 항목과 짐벌 상태를 확인합니다.
   영상·Pi RF 응답·FC 수신을 구분합니다. 오류 원인은 **상세 → 연결 점검/진단**에 표시됩니다.
   FC 점검은 수신 전용이며 짐벌 구동·실제 비행을 검증하지 않습니다.
3. **순찰**을 누른 뒤 풍선을 보여 3배 추적을 확인하고 **좌표 락 · 5.5×**로 관측합니다.
4. 통신만 시험하려면 **상세 → 통신 시험 → 시험 경로 준비 → 모의 출발**을 사용합니다.
   카메라 좌표 경로는 아래 공통 설정을 적용한 뒤 **경로 준비 → Pi 경로 확인**으로 별도 검사합니다.
   Pi 확인은 전체 곡선·시간 계수의 수신 일치와 P/V/A/J 유한성, 구간 P/V/A 연결, 양끝 정지를 검사한 뒤 최대30초 보관합니다. 출발 명령은 아닙니다.
5. **정지** 후 창을 닫습니다. 정지·락 해제는 카메라 응답과 별도로 Pi 경로 보관도 취소합니다.
   영상·짐벌·점검 자식 프로세스가 종료되고 임시 파일은 정리됩니다.

**Pi 경로 확인** 완료 시 `경로 … B/s · 업로드 … s`를 표시합니다. 이는 정규화한 실제 경로
데이터 바이트를 업로드 시작부터 최종 ACK까지 걸린 시간으로 나눈 유효 전송률입니다.
로컬 초기화·종료 시간은 제외하며, 직렬 설정값 57,600bps나 RF 모뎀 최대 속도와 다릅니다.
대기 중에는 1초마다 같은 경로의 RF ACK를 확인합니다. UI는 3.5초간 새 응답이 없으면
보관 표시를 철회하고, Pi는 4초간 새 유효 요청이 없으면 경로를 폐기합니다. 같은 패킷의
재전송은 대기 시간을 늘리지 않습니다. **취소**, 영상 단절·락 유실·세션/교정 변경도 대기를
해제합니다. 정상 영상의 짧은 표적 재탐색 유예와 고정 경로의 관측시각 만료는 구별합니다.
`Pi 폐기 확인`은 RF 취소 ACK를 받은 경우에만 표시하며, ACK가 없으면 `해제 미확인`입니다.
30초가 지나면 경로를 폐기하고 수신 확인 이력만 남깁니다. 새 확인에는 다시 전송해야 합니다.
경로 수신 확인은 상시 Pi 중계 내부에서 처리합니다. FC 출발은 별도의 `--execution-config`
선택 실행 모드이며 기본값으로 활성화되지 않습니다. 곡선 검사는 구간당5개 시점과 경계를
확인하는 계산 검사이며 연속 동역학·실제 FC 추종을 인증하지 않습니다.
FC 좌표 변환은 별도 원점·북쪽 방향·지면고도·기준 revision·FC epoch를 요구합니다.
선택 실행 모드는 실제 FC 피드백과 승인한 경로를 대조한 뒤 출발 요청을 처리합니다.
실물 FC 연결과 현장 좌표 기준 검증은 아직 완료하지 않았습니다.


휴대폰 사진은 탐지·중앙 조준 시험용입니다. 실물 풍선 지름을 사진에 대입한 거리는
휴대폰까지의 측정 거리가 아니므로 실측 경로·비행 좌표 검증으로 해석하지 않습니다.

실물 UI는 왼쪽에 지상 짐벌 영상과 XY 평면·경로거리/고도·고정 시점 XYZ 경로를 묶고, 오른쪽에 기체 도면·수평계·FC 상태를 크게 표시합니다. 아래에는 HOME 수평거리와 상대고도를 큰 숫자로 표시합니다.
드론 내부 HEF 탐지 [`drone/detector.py`](../drone/detector.py)는 Pi에서 별도로 실행하는
프로그램입니다. 노트북 관제는 SSH로 이를 시작하거나 실시간 영상을 수신하지 않습니다.
현재 RF 중계에는 이미지 전송이 없고 상태·경로·명령 패킷만 있습니다. 상세 결과·기록은 **상세**에서 확인합니다.
**드론 출발** 버튼은 항상 보이며, 기본 실행은 현장 프로필과
FC 실행 설정이 없어 비활성입니다. `--field-profile`과 `--execution-config`를 명시한
경우에만 실행기를 연결하고, 최신 FC 상태·좌표 기준·경로 승인 조건을 검사합니다.
조건을 만족해도 사용자가 출발을 눌러야 합니다. 설정과 검증 범위는
[실기체 안내](HARDWARE_GUIDE.md)를 참고하세요.
현재 선택형 FC 실행기는 일반 멀티콥터 전용입니다. **4로터 테일시터 VTOL은 아직 지원·검증이
완료되지 않았으며**, `drone/`의 별도 테일시터 코드가 존재해도 현재 UI의 출발 조건을 통과하지 않습니다.
새 `drone/tailsitter_flight_test.py`도 기본 수평40m·고도30m의 별도 시험 프로그램입니다.
관제의 NED 위치·속도 명령과 테일시터의 자세·추력 명령 사이 제어 연결 및
현재 경로 준비/START 프로토콜 통합이 남아 있습니다. 모의 FC 검사 통과는 실제 PX4 비행 검증이 아닙니다.
실비행 전에는 FC의 모터 기하·추력축·출력 배정을 실제 기체와 대조해야 합니다.
카메라 교정·공통 좌표 기준·실행 프로필과 FC 상태 조건을 임의로 완화해 출발시키지 않습니다.
실행 설정의 전체 필드는 [`field_execution.template.json`](balloon_locator/config/field_execution.template.json)에
있습니다. 미측정 값이 비어 있는 작성용 파일이며, 그대로는 출발 준비를 통과하지 않습니다.

**상세 → 통신 시험 → 시험 경로 준비**는 Pi의 모의 시작 위치를 RF로 받고,
현재 MC 시뮬 프로필로 경로를 계산합니다. 전체 경로는 위에서 본 XY와 거리·고도 그림으로
표시하고, RF로는 32개 점을 보내 개수·SHA256을 확인합니다. 준비 후 **30초 안에 모의 출발**을
누르면 출발 ACK → 위치 표본 5회 → 정지 ACK를 검사합니다. 누르지 않으면 출발하지 않고
시험을 종료합니다. 출발·정지는 Pi 시험 수신기의 메모리 상태만 바꾸며 FC 명령을 보내지 않습니다.
연결 점검과 동시에 실행되지 않습니다. 시험의 8m/s 상한·3m 연속 상승·표적 통과 후 5m 정지는
MC **시뮬 설정**이며 실기체 기본값으로 적용하지 않습니다. 실제 FC 위치 수신이나 드론
추종 시험이 아니며, 설치된 Pi 중계의 메모리 세션만 사용합니다.

경로 패널은 교정된 경로를 우선 표시하고, 그것이 없으면 미교정 추정 경로를 별도로 표시합니다.
세 그래프는 같은 경로를 표시하며 관측 유실과 고정 상태를 구분합니다. 입력 조건과 다음 조치는
**상세 → 경로 조건**에서 확인합니다.
실측 명령 초안이 만료돼도 이미 만든
경로는 검토용으로 남고 재검증 필요를 표시합니다. 줌 변경·락 해제 등으로 경로가 무효화되면
지웁니다. 준비된 경로도 현재 좌표 관측이 만료되면 재검증 필요로 표시하며, 새 관측을 받아도
고정 경로와 원래 관측시각은 바꾸지 않습니다. 실측 임무의 `plan_options`에는 속도·상승 높이·접근 방식을 명시해야 하며,
누락 시 예전 경로 기본값으로 대신 계산하지 않습니다.

USB 검출과 UKF·경로에 같은 교정/지름/축 기준을 적용하려면
[`field_station.template.json`](balloon_locator/config/field_station.template.json)을 복사해
미측정 `null` 항목을 채우고, 확인한 교정파일과 함께 지정합니다.

```bash
balloon-station --field-profile /절대경로/field_station.json
```

장비를 켜기 전 같은 명령에 `--check`를 붙이면 프로필 로드만 검사하고 종료합니다.
영상·짐벌·ROS 노드·UI는 시작하지 않습니다. 종료코드0도 실제 교정 성공·연결·비행 준비를
뜻하지 않습니다. `verified=false` 또는 누락·잘못된 값은 종료코드2입니다.
현장 프로필에는 UI의 좌표 락 배율과 같은 **5.5배에서 측정한 교정값**을 지정해야 합니다.
1배·3배 교정값을 넣고 시작한 뒤 경로가 계속 막히는 경우를 실행 전에 거절합니다.

또는 `BALLOON_FIELD_PROFILE` 환경변수에 같은 경로를 설정합니다. 프로필이 있을 때만 기존
UKF를 같은 프로세스의 executor에 연결하며 영상 수신·YOLO·짐벌 제어기를 추가로 켜지 않습니다.
원본 해상도는 교정파일에서 읽고, 독립 `--width/--height/--calibration-*` 옵션과 섞지 않습니다.
프로필 내용과 교정파일 해시가 같은 관측만 경로에 사용합니다. 기본 `balloon-station`은
교정 없이 영상·픽셀 추적·통신 시험과 별도 추정 경로를 제공합니다. 추정 경로는
UKF 관측이나 실측 임무 입력으로 전달하지 않습니다. 명목 화각과 선형 줌 관계는
가정값이며 실제 렌즈·줌·장착축 교정을 대신하지 않습니다.

템플릿의 원점은 카메라 회전중심, +X는 설치한 정면, +Y는 왼쪽, +Z는 위입니다.
이 템플릿의 `north`는 로컬 기준축 이름이며 지리적 진북 측정값이 아닙니다. 전역 좌표가
필요해지면 카메라 방위와 위치를 실제 글로벌 기준으로 다시 맞춰야 합니다.
초안은 표적3m 앞에서 끝내도록 설정했으며 마지막 접근은 추후 드론 내장카메라가 담당합니다.
현재 내장카메라 최종 접근·실제 FC 경로 추종은 구현·검증되지 않았습니다.

카메라 전원 ON은 세션/로컬 원점의 기준으로 사용할 수 있지만 지면·위경도·진북을
자동 측정하지 않습니다. 카메라 회전중심 `(0,0,0)`과 실제 지면은 다릅니다.
현재 USB 화면의 프레임별 광학좌표와 별도 locator의 3차원 UKF 좌표도 구분합니다.
USB 실행기는 `--field-profile`을 지정했을 때 UKF locator를 함께 실행합니다.
지정하지 않으면 자동 실행하지 않습니다. 필요한 값과 FC 기준은
[실기체 좌표 설정](HARDWARE_GUIDE.md#2-지상-관측-시스템ground-station-설정-체크리스트)을 확인합니다.

노트북 RF 포트는 `BALLOON_TELEMETRY_DEVICE`, `BALLOON_TELEMETRY_BAUD`,
짐벌 제어선은 `BALLOON_GIMBAL_DEVICE`로 지정합니다. 기존 `--pi-host` 인수는 호환용이며
현재 운용에서 접속에 사용하지 않습니다. Pi 포트·속도는 Pi 중계 실행 인수에서 지정합니다.
선택 실행은 양쪽의 동일한 로컬 실행 설정 해시를 대조하며 설정이 바뀌면 다시 준비해야 합니다.
표시용 상태 나이는 노트북의 RF 수신 시각 기준입니다. 호스트 간 시계 동기화나 FC 센서 포착
시각을 실측한 값으로 해석하지 않습니다.

실행별 설정 범위는 다음과 같습니다. 한 실행기의 설정이 다른 모드에도 적용되지는 않습니다.

| 실행 | 적용되는 설정 |
|---|---|
| USB 관측 | `run_usb_balloon*.sh`의 CLI 옵션 |
| Ethernet 지상국 | `config/balloon_locator.yaml` 또는 `--config` 파일 |
| 센서 시뮬레이션 | `run_sensor_sim.sh` CLI와 센서 시뮬레이션 프로파일 |
| 비행 시뮬레이션 | `gazebo.launch.py` 인수와 `stl_pacer_quad.json` |

지상국의 `/balloon/status`, `/balloon/launch_approved`, `/balloon/bridge_status`는
UI·좌표 추정·송신 사이의 고정 토픽입니다. 브리지 설정에서 다른 이름을 지정하면
`--check`와 실제 실행의 사전 검사에서 오류로 차단합니다.

### 터미널에서 연결 점검과 로컬 모의 검사

보통은 UI의 **연결 점검**을 사용합니다. 터미널에서 모듈을 직접 실행할 때는 저장소
루트에서 ROS와 소스 경로를 먼저 설정합니다. 이 설정은 현재 터미널에만 적용됩니다.
선택한 Python에 `rclpy`, ROS 메시지, `pymavlink`, `pyserial`이 필요합니다. 이 노트북의
`python3`에는 설치되어 있습니다. 가상환경을 쓰는 PC에서는 아래 `python3`를 해당 환경의
Python 경로로 바꿉니다. 로컬 모의 검사에는 추가로 NumPy와 pytest가 필요합니다.

```bash
source /opt/ros/humble/setup.bash
export PYTHONPATH="$PWD/ground/balloon_locator:$PWD/ground/support/jol_perception:$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

기본 USB 관제와 같은 ROS 도메인·전송 설정으로 점검하려면 다음을 사용합니다.
Pi 중계가 먼저 실행되어야 합니다. UI 점검과 터미널 점검을 동시에 실행하지 않습니다.

```bash
ROS_DOMAIN_ID=187 ROS_LOCALHOST_ONLY=0 \
FASTRTPS_DEFAULT_PROFILES_FILE="$PWD/ground/balloon_locator/config/fastdds_local_video.xml" \
python3 -m balloon_locator.station_preflight
```

이 명령은 실제 RF 왕복 응답을 점검하고 FC 수신 상태를 읽습니다. ARM·이륙·경로 추종
명령은 보내지 않습니다. USB 포트·baud가 다르면 `--telemetry-device`·`--telemetry-baud`를
명시합니다. 명령 형식만 확인하려면 `--help`를 붙입니다.

UI를 닫은 뒤 FC 상태의 RF 중계만 따로 확인하려면 다음을 실행합니다.
조회는 약3초 수신 후 포트를 해제하고 끝나며, FC에는 메시지를 보내지 않습니다.

```bash
python3 -m balloon_locator.station_live_status --transport telemetry
```

노트북 RF 포트는 `--telemetry-device`·`--telemetry-baud`, Pi 포트는 Pi 실행 인수로 지정합니다.
중계는 선택된 상태 메시지의 원본 MAVLink 패킷만 전달하며, 위치 최대5Hz·자세 최대3Hz,
총2048B/s 이하로 제한합니다(낮은 UART baud에서는 더 낮음). 이는 소프트웨어 상한이며
측정한 무선 전송속도가 아닙니다. 의도적 주기 제한 때문에 MAVLink 순번 간격을
RF 손실률로 계산하지 않습니다. 실내 실제 RF 검사에서 PING 5/5 응답·RTT중앙201.08ms, FC 상태32메시지/3초 수신을 확인했습니다. 이 짧은 표본은 야외 손실률·최대거리 검증이 아닙니다.

다음 검사는 Pi·카메라·RF 모뎀 없이 합성 입력으로 근사 경로 계산과 모의 경로 전송 프로토콜을
검사합니다. 실제 장비 송수신이나 실제 비행 성공을 뜻하지 않습니다.

```bash
python3 - <<'PY'
import os
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory(prefix='balloon_check_') as directory:
    subprocess.run([
        sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
        '--basetemp', directory + '/pytest',
        'ground/balloon_locator/test/test_rough_path.py',
        'ground/balloon_locator/test/test_station_rehearsal.py',
    ], env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', ROS_LOG_DIR=directory), check=True)
PY
```

센서 시뮬레이션 명령은 저장소 루트에서 다음과 같습니다. Gazebo Classic과 패키지 의존성이
필요하며, 영상 렌더링·탐지·좌표만 실행합니다. 실물 장치나 PX4 FC에는 연결하지 않습니다.

```bash
bash ground/tools/run_sensor_sim.sh --seed 42 --radius 50 \
  --height-min 5 --height-max 20 --sway-amplitude 0.5 --seconds 60
```

`--sway-amplitude 0.5`는 중심에서 좌우 ±0.5m, 전체 이동 폭 1m입니다. `--seconds`는
시험 1회당 실제 경과시간 제한입니다. 기본 OpenCV 모드와 학습 모델을 쓰는
`--detector-backend yolo_opencv` 모드는 구분하며, YOLO에는 모델 경로·클래스·GPU 환경을
따로 지정해야 합니다. 세부 옵션은 `bash ground/tools/run_sensor_sim.sh --help`에서 확인합니다.

### 영상과 좌표 기록

USB 실기체 UI에서 유효한 **드론 출발** 요청을 누르면, 원본 짐벌 영상 녹화를 준비한 뒤
현재 경로·표적·실행 상태를 다시 검사하고 출발 요청을 전달합니다. 저장 준비 실패 또는
조건 변경은 화면에 표시하며 명령을 보내지 않습니다. 중복 클릭으로 세션을 추가하지 않습니다.
이미 수동 기록 중이면 같은 폴더에 영상을 추가합니다.

기본 상위 폴더는 `~/Videos/balloon-station`이고 **상세 → 기록**에서 바꿀 수 있습니다.
세션에는 `gimbal_video.mkv`(H.264), `gimbal_frames.csv`(영상 시각·생략 정보),
`telemetry.jsonl`, `selected_target.csv`, `events.jsonl`, `manifest.json`을 저장합니다.
원본 해상도를 유지하며 별도 작업 스레드에서 최대15fps로 인코딩합니다. 영상은 화면 반전·박스
없는 원본이고, 관측·짐벌·경로와 FC/RF·실행 상태는 JSONL에 따로 기록합니다.
인코더 입력 시각에 따른 가변 프레임 간격을 유지하고, 원본 ROS 시각과 로컬 수신·쓰기 시각,
큐에서 생략한 프레임 수와 종료 시 마지막 프레임 반복 여부를 CSV에 구분합니다.

**UI 기록 종료** 또는 UI 창 닫기까지 녹화합니다. 착륙만으로 자동 종료하지 않습니다.
유효하지 않은 출발 클릭은 녹화를 시작하지 않으며, 수동 **UI 기록 시작**만 누른 경우에는
기존 좌표·상태 기록부터 시작합니다. 시뮬 UI의 기본 기록 위치와 방식은 그대로입니다.

JSONL에는 수신한 USB·풍선·좌표 송신 상태를 기록합니다. CSV에는 변경된 관측·유효성 상태를
최대 10Hz로 기록하며, 카메라 광학 XYZ와 NED를 다른 열에 넣습니다. 오래되거나 무효인
좌표는 비워 두고, 휴대폰 사진의 가정 거리는 `photo_range_m`로 분리합니다. 같은 관측을
화면 갱신 때마다 새 측정으로 반복 기록하지 않습니다. 공통 CSV 형식 버전은4이며 rosbag은 포함하지 않습니다.

USB 관제는 공통 현장 프로필과 유효한 현재 관측으로 로컬 경로를 생성하고 검토할 수 있습니다.
Pi 경로 보관과 실제 FC 비행 실행은 별개이며 현재 실제 실행기는 연결되지 않았습니다.
비행 시뮬레이션은 목표 잠금 뒤 계획과
비행 데이터를 임시 파일에 자동 작성하고 정상 종료 시 삭제합니다. 보존하려면
`static_output:=/절대경로`를 명시합니다. ROS·Gazebo의 별도 진단 로그는 좌표·비행 기록과 구분합니다.

## 코드와 문서의 역할

| 위치 | 책임 |
|---|---|
| `balloon_locator/balloon_locator/` | 영상 입력, 공통 검출·좌표 추정, 짐벌/송신, UI 어댑터, 센서 시뮬레이션 및 MC 임무 |
| `balloon_locator/config/`, `balloon_locator/launch/` | 실측값을 넣는 하드웨어 설정과 명시적인 시뮬레이션 프로파일 |
| `support/jol_perception/`, `support/jol_sim/` | 이 저장소에 포함한 UI·경로·MAVROS·Gazebo 지원 코드. 외부 workspace 설치본을 요구하지 않음 |
| `../drone/` | 공통 MAVLink 도구, 온보드 탐지, 별도 기존 기체 실행기. 현재 지상국의 선택형 MC 실행과 테일시터 실행은 구분 |
| `balloon_locator/balloon_locator/station_*.py`, `field_*.py` | 지상 UI의 RF 점검·경로 보관·선택형 Pi/FC 실행. `station_relay`는 Pi에서 상시 실행 |
| `tools/tailsitter_guidance.py` | 별도 기존 테일시터 실험. 기본 MC 경로의 실기체 실행부가 아님 |
| [실행·빌드](docs/run.md), [하드웨어](HARDWARE_GUIDE.md) | 설치와 모드별 운용 설명 |
| [과거 알고리즘](ALGORITHMS.md), [과거 동역학 조건](docs/dynamics.md), [과거 검증](docs/validation.md) | 당시 설계·조건·결과. 현재 기본값이나 새 실험 통과 근거로 사용하지 않음 |

검출 기본값은 `opencv`이며 USB와 ROS 검출 노드가 같은 `DetectionPipeline`을 사용합니다.
선택형 `yolo_opencv`는 원본 빨강·형상 후보를 확대해 학습 모델로 확인하고, 원본 OpenCV 윤곽으로 중심·지름을 측정합니다.
후보 박스와 실제 윤곽 지름을 구분하고, 추적만 성공한 박스로 거리를 만들지 않습니다.
이 윤곽 측정은 교정된 좌표 흐름의 설명입니다. 별도 `--rough-path-preview` 미리보기는
신선한 실제 YOLO 박스의 가로폭을 쓰며, 단일거리 보정도 이 박스 측정 방식에 종속됩니다.
좌표 품질 검사 뒤 고정 목표를 승인하고 경로를 생성합니다. 학습 가중치와 실제 영상 성능은 별도 검증 대상입니다.

### 학습한 YOLO 모델 연결

현재 로컬 모델은 `/home/xogus/balloon/best.pt`이며 클래스 `0`은 `red`입니다.
기존 `best` 폴더는 가중치 압축 해제본이어서 `balloon`으로 이름을 바꿨습니다.
원본 `/home/xogus/best.pt`는 보존하고 동일한 가중치를 `balloon/best.pt`에 복사했습니다.
실행기는 설치된 GPU 환경 `~/.venvs/balloon-cu128/bin/python`을 우선 선택해
GPU 0과 같은 크기 ROI 배치를 사용합니다. 이 환경이 없으면 기존 CPU 환경
`~/.venvs/balloon/bin/python`을 사용합니다. GPU 환경이 있지만 CUDA 추론에 실패하면
CPU로 조용히 전환하지 않고 오류를 표시합니다.

```bash
cd /home/xogus/px4_ros2/.upstream/main/ground
./tools/run_usb_balloon_yolo.sh
./tools/run_usb_balloon_yolo.sh --help
```

기본 720p·공통 UI·표시 좌우반전을 그대로 사용하며, YOLO 후보와 OpenCV 원본 윤곽을
결합하는 **관측 전용** 실행입니다. 다른 장치는 `--device`로 지정합니다. Python과 가중치 위치는
각각 `BALLOON_YOLO_PYTHON`, `BALLOON_YOLO_MODEL` 환경변수로 바꿀 수 있습니다.
Ethernet 실행기도 같은 환경이 있으면 사용합니다. `BALLOON_PYTHON`으로 선택하면
설정 검사·ROS launch·검출/제어 노드·UI 모두 같은 Python을 사용합니다.

RTX 5060에서 검증한 별도 GPU 환경은 `/home/xogus/.venvs/balloon-cu128`입니다.
기존 CPU 환경과 가중치를 보존하고 PyTorch2.9.1+cu128, torchvision0.24.1+cu128,
Ultralytics8.4.220, NumPy1.26.4, OpenCV contrib4.10.0.84를 사용합니다.
GPU를 선택하려면 다음과 같이 실행하고 카메라·사진 시험 옵션은 뒤에 그대로 추가합니다.

```bash
BALLOON_YOLO_PYTHON=/home/xogus/.venvs/balloon-cu128/bin/python \
  ./tools/run_usb_balloon_yolo.sh --yolo-device 0 --yolo-batch-rois
```

`--device`는 카메라 장치, `--yolo-device`는 추론 장치입니다. CPU 연산은
`--yolo-device cpu --no-yolo-batch-rois`로 선택합니다. `BALLOON_YOLO_PYTHON`을 직접
지정하면 그 환경을 그대로 사용하고 추론 장치는 기존 CPU 기본값을 유지하므로,
사용자 지정 GPU 환경은 위 예시처럼 `--yolo-device 0`도 전달합니다.
Ethernet은 `BALLOON_PYTHON`에 위 Python 경로를 지정하고 YOLO 설정의
`yolo_device: '0'`를 **문자열**로 설정합니다. GPU 선택은 짐벌 제어 모드를 활성화하지 않습니다.
GPU 환경의 실제 모델 추론을 확인했지만 작은 풍선의 탐지율·거리 정확도를 보증하지는 않습니다.
처리율은 기본 `--process-fps 10` 상한을 유지하며, USB 단절이나 카메라 자체 정지는 별도 문제입니다.

`--yolo-batch-rois`는 같은 프레임·같은 단계에서 원본 크기가 같은 ROI만 묶어 추론합니다.
색상 후보 확인 후 fallback을 결정하는 순서와 원본 좌표는 유지하며, 프레임을 모아 기다리지 않습니다.
RTX 5060 비교에서 처리시간 감소를 확인한 옵션으로, GPU 환경 자동 선택 시 켜집니다.
기본 USB 실행기와 ROS 설정에서는 별도 선택 옵션입니다.
`--no-yolo-batch-rois`로 기존 개별 추론과 비교할 수 있고 상태의 `yolo_batch_rois`로 적용 여부를 확인합니다.
Ethernet/ROS에서도 설정의 `yolo_batch_rois: true`로 같은 옵션을 선택합니다. `yolo_acquisition_tiles`
와 별개이며, `DETECTOR_CONFIGURATION` 시작 로그로 실제 모델·장치·두 옵션을 확인합니다.
기본 하드웨어 YAML은 `opencv`/CPU이므로 GPU Python 선택만으로 YOLO가 켜지지는 않습니다.

USB 영상 발행과 YOLO 추론은 분리됩니다. 최신 영상 한 장과 실행 중인 추론 한 개만 유지하며,
대기 프레임을 쌓지 않습니다. 같은 프레임의 동일 ROI 추론은 재사용하지만 다음 프레임에서는
다시 추론합니다. `/balloon/usb_status`의 `processing_ms`, `inference_calls`,
`result_source_sequence`로 처리 지연을 확인할 수 있습니다. 원본 화면이 갱신되어도 추론 결과는
촬영한 원본 프레임의 시각을 유지하며, 500ms를 넘긴 결과는 좌표·조준에 사용하지 않습니다.

사용자가 학습한 로컬 `.pt` 파일과 **해당 모델의 풍선 클래스 번호**를 명시합니다.
아래 `0`은 예시이며 학습 데이터의 class mapping을 확인해서 바꿉니다.

```bash
./tools/run_usb_balloon.sh --detector-backend yolo_opencv \
  --yolo-model-path /absolute/path/best.pt --yolo-class-id 0
```

USB의 `yolo_opencv`는 `--gimbal-serial`로 SIYI SDK UART 제어를 연결할 수 있습니다.
추론은 단일 worker에서 실행하며 제어기는 현재의 강한 실제 관측만 사용합니다.
`--gimbal-ip` 조합은 여전히 거부합니다. Ethernet 제어는 별도 ROS 지상국의 `track` 모드를 사용합니다.

선택 옵션은 `--yolo-confidence`(기본0.5), `--yolo-imgsz`(기본640), `--yolo-device`(기본cpu)입니다.
추론 크기를 높이면 속도와 메모리 요구도 바뀌므로 실제 장치에서 처리 지연을 확인해야 합니다.
이 모드는 빨간 풍선용이며 `--target black-round` 시험에는 기본 `opencv`를 사용합니다.
Ethernet은 같은 이름의 underscore YAML 키를 사용합니다. [설정 예시](HARDWARE_GUIDE.md#21-yolo와-opencv-결합-설정)를 참고하세요.

`ultralytics`와 `torch`는 선택 의존성이며 위 YOLO 환경에서 사용합니다. 기존 패키지 재정비의
가짜 모델 검사와 이번 실제 모델 실행은 구분하며, 모델 연결만으로 야외 검출 정확도를 보증하지 않습니다.
파일·클래스·의존성이 준비되지 않으면 명시적으로 실패하며 OpenCV로 몰래 전환하거나 모델을 다운로드하지 않습니다.
YOLO 박스만 있고 유효한 원본 윤곽이 없으면 측정값을 발행하지 않습니다. YOLO confidence는 미터 단위 오차가 아닙니다.
USB의 temporal 추적이 켜져 있으면, 확정된 현재 원본 YOLO 박스와 단일 강한 후보·원본 윤곽의
대응을 검사해 측정합니다. 이 경로에는 중복 CSRT 확인을 요구하지 않습니다.
평활화·예측 박스의 크기는 거리 입력이 아니며, 약한 관측·모호성·오래된 결과도 새 좌표를 만들지 않습니다.
`--no-yolo-temporal-tracking`과 OpenCV 모드는 기존 CSRT 확인 경로를 유지합니다.
USB 공통 UI에서는 YOLO 후보를 `ballon … / NO RANGE`로 표시합니다. 연속 3회 YOLO 관측으로
확정한 2D 표적은 녹색 실선, 짧은 미탐 예측은 노란 점선으로 표시합니다. 기본 최대0.8초 동안
실제 시간차 기반 칼만 예측 ROI에서 재탐색하고0.5초마다 전체 화면을 검색합니다.
급반전·급감속으로 기존 연관과 최근 겹침 재획득이 모두 실패하면, 근처의 같은 크기·클래스
후보가 하나뿐인 경우 연속 두 번의 강한 새 관측으로 속도를 재설정합니다.
첫 후보는 예측과 최근 실측 양쪽에 가까워야 하고, 두 번째는 최근 실측과 첫 후보의
위치·크기 일관성을 확인합니다. 비슷한 후보가 경쟁하면
`tracking_ambiguous`로 표시하고 박스·사진 환산 거리·좌표·명령 갱신을 보류합니다.
모호성 보류 중에는 후보 하나가 남거나 영상이 잠시 끊겼다는 이유로 다른 표적을 자동 확정하지 않습니다.
같은 클래스의 강한 후보가 기본0.8초 동안 연속 사라지면 새로 탐색하며,
운영자가 추적을 처음부터 시작하려면 프로그램을 종료한 뒤 다시 실행합니다.
위 모호성 보류가 아닌 일반 유실이0.8초를 넘으면 기존 추적을 초기화하고3회 관측으로
새 표적을 획득합니다. 이때 같은 모양의 다른 풍선을 원래 표적과 구분하는 ID 보장은 없습니다.
이는 USB의 정지 카메라 시각 추적 정책이며, 별도 ROS 짐벌 경로의 물리 검증을 뜻하지 않습니다.
`/balloon/usb_status`에는 원시 후보 수 `raw_yolo_candidates`, 모호성 `tracking_ambiguous`,
재획득 `visual_reacquired`, 마지막 관측 `visual_observed_bbox`와 그 나이
`visual_observation_age_sec`, 관측과 필터 중심의 차이 `visual_residual_px`가 포함됩니다.
중심 차이는 실제 위치 오차가 아니며 예측 중에는 새 값으로 계산하지 않습니다.
처음부터 작게 보이는 표적은 기본 `--yolo-color-candidate-rois`로 보완합니다.
원본 HSV 마스크를 축소하거나 opening하지 않고 느슨한 색상·형상 후보를 찾은 뒤,
여백을 포함한 최소96px crop을 YOLO 입력으로 확대합니다. 후보는 추적 대상 우선으로
프레임당 최대3개씩 순환하며, YOLO 박스와 원본 후보의 위치·크기 대응을 확인합니다.
확정에 실패하면 추적 ROI 또는 전체 탐색을 사용하고,0.5초 주기의 전체 탐색도 유지합니다.
이미 표적이 확정되어 있다면 다른 빨간 물체가 검출되어도 기존 표적의 ROI 재탐색을 생략하지 않습니다.
확정된 동안에는 이번 프레임에서 동일 표적으로 연결된 강한 실제 관측만 거리·조준에 사용합니다.
약한 관측·예측 중 다른 물체의 강한 후보가 들어와도 그 후보로 조준을 바꾸지 않습니다.
추가 타일은 색상 확인이 실패한 미확정 상태에서0.5초마다 최대2개씩 순환합니다.
따라서 새 모드는 한 프레임 최대6회 추론이며, CPU 지연이500ms를 넘으면 결과를 폐기합니다.
`--no-yolo-color-candidate-rois`로 이전 YOLO 우선 방식과 비교할 수 있습니다.
그 경우 기존 최대6개/회 타일 탐색으로 돌아갑니다. `--no-yolo-acquisition-tiles`는
추가 타일만 끕니다. ROS 설정은 `yolo_color_candidate_rois: true`입니다.
색상 crop 수와 후보 수는 `/balloon/usb_status`의 `color_roi_count`,
`color_candidate_count`로 확인합니다. 값은 프레임별 집계이며 탐지 정확도가 아닙니다.
USB 빨간 풍선 모드는 YOLO 후보의 원본 박스 안에 기존 HSV 빨강 범위 픽셀이10% 이상 있어야
표시·확정·갱신합니다(`--yolo-min-color-fraction`,0이면 비교용 해제).
이 색상 보완은 검은 의자 등의 오탐을 줄이기 위한 초기값이며 조명·노출에 따른 검증이 필요합니다.
초기 후보의 형상 조건은 느슨하며, 거리용 원형성·완전 윤곽 조건은 별도의 metric 측정에서 엄격하게 검사합니다.
`--no-yolo-temporal-tracking`으로 기존 프레임별 후보 방식과 비교할 수 있습니다.
`/balloon/yolo_proposals`와 `/balloon/visual_target`은 표시 전용이며 좌표·짐벌 제어에 사용하지 않습니다.
원본 윤곽 검사가 실패해도 2D 추적은 유지할 수 있지만, 보정된 거리 측정은 생성되지 않습니다.
Ethernet ROS 검출기는 별도 `/balloon/aiming_target`으로 현재 원본의 완전한 단일
고신뢰 YOLO 관측을 발행합니다. `track`은 신선한 자세와 연속3회 관측을 확인해 조준하며,
예측·부분 박스·다중 후보·미탐은 조준에 사용하지 않습니다. 이 박스는 거리용 지름이 아닙니다.
엄격한 원본 윤곽 측정은 기존 `/balloon/detections`에만 발행합니다.

### 50~60m 대각선 거리의 작은 풍선

지름0.30m·중앙 조준·명목 HFOV81° 조건에서 예상 원본 지름은 다음과 같습니다.
대각선 거리는 카메라 광학 중심과 풍선 중심 사이 거리이며 수평 반경과 다릅니다.

| 영상 | 50m | 60m |
|---|---:|---:|
| 1280×720 | 4.50px | 3.75px |
| 1920×1080 | 6.74px | 5.62px |

이는 투영 계산이며 실물 탐지율이 아닙니다. 후보 확대는 최초 인식을 돕지만 새 공간 정보를
생성하지 않습니다. 작은 표적 탐지와 정밀 좌표 확보를 별도로 판정합니다. 기존 최소지름·
보정·불확실도 조건을 낮춰 경로를 생성하지 않습니다. 실물 지름·렌즈별 보정과 설치 자세,
원거리/작은 풍선 및 빨간 비풍선 배경 자료 검증이 필요합니다. A8 mini의 줌은 디지털이므로
정밀한50~60m 좌표에는 광학 줌/협각 센서 또는 별도의 거리 측정 수단도 검토해야 합니다.
[SIYI 공식 사양](https://www.siyi.biz/en/product/tri-axis-single-camera-gimbal/a8-mini/spec/)

## 기본 MC 시뮬레이션 조건

기본 구성은 총 2kg 가정 STL 멀티콥터, 오른쪽 40m·높이 10m의 30cm 풍선, 3m 수직 이륙·3차 Bézier·가상 게이트 통과·5m 뒤 대기입니다. 사용자 락과 발사가 필요하며, 중단·실패 시 이륙점 복귀·착륙을 요청합니다.

기본 `camera_profile:=a8_mini_720p`는 1280×720·15Hz, [SIYI A8 mini 공식 명목 사양](https://www.siyi.biz/en/product/tri-axis-single-camera-gimbal/a8-mini/spec/)의 HFOV 81°를 사용하는 가상 센서입니다. 실측 왜곡·코덱·노출·지연은 미반영입니다. 40m의 30cm 표적은 명목 약 5.6px로, 좌표 추정 최소8px보다 작습니다. 따라서 **720p 시작 설정은 표시·연결 시험용이며 원거리 락·발사를 보장하지 않습니다.** 1080p 비교는 `camera_profile:=a8_mini_1080p`로 선택할 수 있으며, 기존 불확실도 기준은 낮추지 않았습니다.

## 현재 로컬 PC에서 실행

### 카메라 검출·좌표 시뮬레이션 (비행 없음)

사용자가 지정한 새 센서 시험은 기존 비행 시나리오와 별도로 실행합니다.
빨간 풍선 한 개를 카메라 중심의 **수평 반경50m 원 안에서 면적 균일하게**,
지면 위 **5~20m** 높이에 무작위 배치합니다. 풍선 지름은 기존 가정30cm이며,
기본값은 한 trial 동안 정지입니다. 매 실행마다 새 위치를 뽑고 출력된 seed로 재현할 수 있습니다.
`--sway-amplitude .5 --sway-period 3`을 추가하면 중심에서 좌우 ±50cm(전체 폭1m)
안의 무작위 지점으로 3초마다 부드럽게 이동합니다. 높이는 유지하고 최초 카메라→풍선
수평 방향에 수직으로 움직이며, seed와 시뮬 시간으로 재현됩니다. 전체 폭50cm를 원하면 `.25`입니다.

```bash
cd /home/xogus/px4_ros2/.upstream/main/ground
./tools/run_sensor_sim.sh
# 같은 배치로 반복, 창 없이 검증:
./tools/run_sensor_sim.sh --seed 11 --trials 3 --headless
# 좌우 흔들림 검사; 카메라/좌표만 실행하며 비행체는 실행하지 않음:
./tools/run_sensor_sim.sh --seed 11 --sway-amplitude .5 --sway-period 3
# 가상 협각 광학 비교. A8 mini의 디지털 줌이나 실물 성능이 아님:
./tools/run_sensor_sim.sh --seed 11 --profile telephoto_reference --stop-after-valid 100
# 같은 학습 가중치와 GPU로 센서 경로 검사(기본 OpenCV 검사와 구분):
BALLOON_PYTHON=/home/xogus/.venvs/balloon-cu128/bin/python ./tools/run_sensor_sim.sh \
  --headless --seed 7 --detector-backend yolo_opencv \
  --yolo-model-path /home/xogus/balloon/best.pt --yolo-class-id 0 --yolo-device 0 \
  --yolo-imgsz 640 --yolo-color-candidate-rois --no-yolo-acquisition-tiles
```

현재 소스의 Gazebo 플러그인을 임시 빌드하고, Gazebo 카메라 영상 → 기존 OpenCV
빨강 윤곽 검출 → 영상 중심 오차에 따른 가상 짐벌 조준 → 보정된 투영과 시각 정렬 TF를
이용한 미터 좌표 계산을 실행합니다. 실기체와 같은 Qt 대시보드에서 `센서 시뮬레이션`으로
표시하며 창을 닫거나 Ctrl+C로 종료합니다. 기본 영상은1280×720/HFOV81°입니다.
가상 짐벌은 전체 원 탐색을 위해 yaw360°와
pitch±90°를 허용하므로 실제 A8 회전 제한·모터 동역학을 검증하는 모델이 아닙니다.

`/balloon/status`의 NED 좌표는 시뮬 월드 원점 기준 **N=북, E=동, D=아래(m)**입니다.
실제 스폰 정답은 별도 읽기 전용 평가기만 받아 위치 오차를 계산하며 검출·추정·조준에는
주입하지 않습니다. 출력 JSON은 최소5개 유효 좌표, 시작 후10초 연속 중앙 추적과 종료 시
신선도, 최대3D 오차1m 이하, 스폰 오차0.1mm 미만을 함께 검사합니다.
흔들림 모드의 오차는 영상 촬영 시각에 정렬한 정답으로 평가하고, 중심 배치와 이동 범위도
별도로 검사합니다. 승인된 모든 유효 관측이 원래 촬영 시각의 정답과 대조돼야 합격합니다.
`truth_unmatched_valid_samples`가 1개라도 남으면 좌표/전체 판정은 실패하며, 아직 정답을
기다리는 관측은 원본 시각으로만 재평가합니다. 중복 노출은 한 번만 세고 이미 거부된
후보의 정답 누락은 별도 진단으로 남깁니다. 최신 위치로 대체하거나 외삽하지 않습니다.
움직이는 풍선은 `target_is_static=false`로 표시해 정지 표적용 최종 구간 유실 예외를 차단합니다.
`--stop-after-valid N`도 이 기준을 통과해야 조기 종료합니다. 기본 제한은240시뮬초/360실제초입니다.

기본 A8 조건의 작은 원거리 풍선은 검출돼도 기존 불확실도 기준 때문에 좌표가 거부될 수
있습니다. 화면의 필터 관측값이 표시되어도 유효성/보류 사유를 통과하기 전에는 송신 목표가 아닙니다.
12°의 `telephoto_reference`는 알고리즘 비교용 가상 광학 조건입니다. 렌더링은 이상적 조명·
구형 풍선을 가정하며 실제 야외 검출률, USB/Ethernet 지연, 실제 보정·회전·비행은 미검증입니다.
새 YOLO 모델의 학습·성능 검증은 포함하지 않습니다.
시작 시 `SIMULATION_DETECTOR`에 실제 전달 설정을 출력합니다. ROS 검출 노드는 움직이는
짐벌 영상에 USB의 정지 카메라용 시간 추적을 적용하지 않으며, 분할 탐색은 명시적으로 선택합니다.
`BALLOON_PYTHON`으로 시뮬 전체의 Python을 지정할 수 있습니다. 생략하면 PATH의 `python3`를
사용하며, 잘못 지정한 경로를 다른 환경으로 자동 대체하지 않습니다.
반경50m·높이5~20m 조건은 사선거리60m를 포함하지 않으므로 60m 검증으로 보고하지 않습니다.

실행 중 파일은 private 임시 폴더를 사용하고 종료 시 삭제합니다. 영상·bag·결과 파일을
상시 저장하지 않으며 실제 카메라·UDP 제어·PX4를 시작하지 않습니다.

### 실제 A8 mini HDMI–USB 풍선 추적

영상 연결 구성: **A8 mini HDMI → HDMI–USB 캡처 변환기 → 노트북 USB**. 아래 실행기는
기존 빨강 HSV/윤곽 검출기와 SIYI 짐벌 제어기를 사용하며 실영상만 표시합니다.
실행기는 같은 작업 폴더의 중복 미리보기를 차단합니다. 기존 창을 Q/Esc로 종료한 뒤
다시 실행하면 잠금이 해제됩니다. `python -m` 직접 실행이나 다른 복사본까지 잠그지는 않습니다.

```bash
cd /home/xogus/px4_ros2/.upstream/main/ground
./tools/run_usb_balloon.sh
```

노트북 내장 카메라로 임시 검출 시험을 할 때는 장치와 허용 옵션을 함께 지정합니다.
현재 HP 노트북의720p 입력·20Hz 처리 목표 예시:

```bash
./tools/run_usb_balloon.sh --allow-integrated-camera \
  --device /dev/v4l/by-id/usb-DUKUF0A8PLN30N_HP_True_Vision_FHD_Camera_200901010001-video-index0 \
  --width 1280 --height 720 --process-fps 20
```

기본 실행은 내장 카메라를 계속 차단하며, 외장 장치가 끊겨도 내장 카메라로 바꾸지 않습니다.
내장 시험에는 `--gimbal-ip`를 넣지 않습니다. 보정파일을 지정하지 않으면 박스·픽셀 위치만
시험하고 미터 좌표는 발행하지 않습니다. A8 보정값을 내장 카메라에 재사용하면 안 됩니다.

휴대폰 풍선 사진으로 YOLO 추적과 **가정에 따른 참고 거리**를 시험하는 명령:

```bash
BALLOON_YOLO_PYTHON=/home/xogus/.venvs/balloon-cu128/bin/python \
./tools/run_usb_balloon_yolo.sh --yolo-device 0 --allow-integrated-camera \
  --device /dev/v4l/by-id/usb-DUKUF0A8PLN30N_HP_True_Vision_FHD_Camera_200901010001-video-index0 \
  --photo-test --balloon-diameter-m 0.30 --photo-test-hfov-deg 60
```

기본720p·처리10Hz·좌우반전입니다. 지름0.30m와 수평화각60°는 이 사진 시험의 가정이며
내장 카메라의 보정값이 아닙니다. 박스 폭으로 계산한 등가 거리는 휴대폰까지의 실측 거리나
사진 속 원래 풍선의 촬영 거리가 아닙니다. 사진 모드는 metric 좌표·제어 발행을 차단합니다.
예측 중에는 새 거리값을 만들지 않으며, 사진 확대/축소만으로도 참고 거리가 변합니다.
표적이 원본에서 몇 픽셀뿐이면 분할 탐색도 없는 세부 정보를 복원할 수 없습니다.
실기체 경로는 보정된 카메라·풍선 크기·지상 기준 자세와 거리 불확실도 검증을 통과한
좌표를 사용해야 합니다. 사진 시험값이나 예측 박스는 그 경로의 입력으로 전송하지 않습니다.

검은색 케이블 릴로 대신 시험할 때는 `./tools/run_usb_balloon.sh --target black-round`를
사용합니다. 밝은 배경에서 둥근 면 전체가 보이게 둡니다. 빨간 풍선 모드와 구분하고
검출 class도 `black_round_test_object`로 발행합니다. 이 옵션은 어두운 원형 윤곽 시험이며
케이블 릴 종류를 의미적으로 분류하는 모델은 아닙니다. 기본값은 계속 `red-balloon`입니다.

720p(1280×720) MJPEG 30fps 입력을 요청하고 기본 10Hz로 검출해 시뮬레이션과 같은
Qt 대시보드에 표시합니다. 기본 좌우반전은 영상 표시와 박스에만 적용합니다.
`--viewer opencv`로 기존 간단한 직접 표시창을 선택할 수 있습니다.
`--process-fps 20`으로 처리 목표를 높일 수 있지만 실제 속도는 입력과 처리 부하에 따라 다릅니다.
직접 표시창은 최신 영상 한 장만 유지하고 하단에 순번·최근 표시 FPS·호스트 수신 후 경과시간을
표시합니다. 이 시간은 센서 노출부터의 지연이 아닙니다. 노란 박스는 후보,
초록 박스는 가까운 위치에서 3프레임 연속 확인된 표적입니다. 기본 최소 지름24px는
현재 실내 시험용이며 기존 40m/8px 시뮬레이션 조건과 다릅니다.
`--min-diameter 12 --confirm-frames 4`처럼 조절할 수 있습니다. 빨간 원형 무늬도
후보가 될 수 있으므로 색·형상 검출을 의미적 풍선 분류나 실물 추적 성공으로 해석하지 않습니다.
원형도만 통과하는 빨간 사각형을 줄이기 위해 원본 윤곽과 피팅 타원의 반경 일치도도 확인합니다.
평균 반경 오차는 5% 또는 작은 윤곽의 픽셀 양자화 0.5px까지 허용합니다. 이 추가 조건은
합성 사각형·원·타원으로 검증했으며 실제 풍선의 변형·역광·빠른 움직임 성능은 미검증입니다.

OpenCV 모드와 temporal 추적을 끈 YOLO 모드는 확정 후 CSRT로 새 프레임의 위치를 추적해
짧은 윤곽 검출 누락을 보완합니다.
마지막 윤곽 검출 후 기본0.8초까지 허용하며, `--track-grace-sec 0`으로 끌 수 있습니다
(허용0..2초). 추적 성공·색상·위치·크기 검사를 통과해야 하고, 재검출도 현재 박스와
겹쳐야 이어집니다. CSRT 실패·시간 초과에는 해제 후 다시3프레임을 확인합니다.
화면의 `TRACKING`은 새 영상으로 갱신한 추적 박스이며 실측 지름은 없습니다.
`/balloon/detections`에는 윤곽 검출의 중심·지름만 발행하고,
`/balloon/tracking_target`에는 실제 박스를 발행해 짐벌 조준에 사용합니다.
고정된 마지막 박스를 계속 발행하는 방식이 아니며, 이 보완만으로 장시간 가림이나
야외 배경 혼동이 해결되지는 않습니다. [OpenCV 4.5.4 CSRT](https://docs.opencv.org/4.5.4/d2/da2/classcv_1_1TrackerCSRT.html).

기본 입력은 `/dev/v4l/by-id/usb-MACROSILICON_USB_Video-video-index0`입니다.
장치 번호가 바뀌어도 같은 ID로 다시 연결하며 내장 웹캠으로 대체하지 않습니다.
다른 캡처 장치는 `--device /dev/v4l/by-id/해당장치-video-index0`로 지정합니다.
요청한 출력 크기에 맞춰 종횡비를 유지하고 필요한 여백을 넣습니다. 장치가 다른 입력
해상도로 협상하면 출력 크기와 원본 해상도는 다를 수 있으며, 다른 장치·해상도의 화질은 별도 확인이 필요합니다.
GC553의 Linux 스트림 시작 문제를 고친 드라이버는 아니므로 GC553는 별도 검증이 필요합니다.
영상 단절·0.5초 이상 수신 지연·2초 동일 영상 반복 시 추적 표적을 지웁니다.
검출·추적이 끝났을 때 수신 후0.5초를 넘었으면 `PROCESSING DELAY`와
`processing_stale` 상태를 표시하고 좌표·추적 표적을 무효화합니다. 추론 자체를0.5초에 강제 중단하는 기능은 아닙니다.
동일 영상 검사는 보수적인 휴리스틱이며 센서 촬영시각이나 영상 지연을 보증하지 않습니다.

카메라 기준 거리·좌표는 **현재 렌즈 설정과 해상도에서 측정한 ROS 보정 YAML**과
**실측 풍선 지름**을 함께 지정해야 활성화됩니다. 예를 들어 지름을 실제로30cm로 측정했다면:

```bash
./tools/run_usb_balloon.sh --calibration-file /경로/실측_카메라.yaml --balloon-diameter-m 0.30
```

`0.30`은 예시이며 실제 측정값으로 바꿉니다. `--width`·`--height`도 보정파일 크기와
일치해야 합니다. 보정 모드에서는 자동 확대·패딩을 하지 않고 실제 USB 입력 해상도를
확인하며, 미확인·불일치 입력은 차단합니다. 검출·원본 영상·미리보기에는 같은 왜곡 보정
영상을 사용하고 `/camera/camera_info`에 같은 시각과 좌표계를 발행합니다.

좌표는 `/balloon/position_camera`의 `PointStamped`이며 `a8_camera_optical` 기준
**X=오른쪽, Y=아래, Z=앞쪽, 단위m**입니다. 화면과 `/balloon/usb_status`에 거리,
좌표 유효 여부와 이유를 표시합니다. 원래 윤곽 검출의 중심·지름만 계산에 사용하며,
CSRT 추적 박스·검은 릴·미보정·실측 지름 미설정·영상 미수신에는 좌표를 발행하지 않습니다.
기본 실행은 계속 픽셀 검출만 수행합니다. 시각은 `host_receive`이며, 알려진 구체의 투영 타원
중심과 두 축의 평균 지름을 역산합니다. 광축 밖 표적에도 같은 구체 모델을 적용하며 기존
`fD/d` 작은각 근사를 실제 좌표 계산에 사용하지 않습니다. `valid`는 제공한 보정·지름으로 기하 추정이 가능하다는 뜻이며,
**추가한 좌표 기능의 실제 하드웨어 정확도는 검증하지 않았습니다.**

HDMI–USB는 영상 입력입니다. **물리적 자동 회전에는 A8 mini Ethernet 제어 연결**과
실제 카메라 IP가 추가로 필요합니다. 연결·방향을 확인한 뒤:

```bash
./tools/run_usb_balloon.sh --gimbal-ip 192.168.144.25 --max-rate 15
```

위 IP는 기본값 예시입니다. 직접 연결된 경로와 정상 SIYI 자세 응답이 있어야 회전 명령을
통과시킵니다. 제어 연결이 끊기거나 표적을 잃으면 정지를 요청하며 자동 탐색은 사용하지
않습니다. `--yaw-sign 1 --pitch-sign -1`은 초기 설정으로 실물 방향 검증이 필요합니다.
`--max-rate`는 SDK −100…100 명령 단위이며 도/초가 아닙니다. UDP 송신 성공을 실제
회전·정지 확인으로 표시하지 않습니다. 제어선 연결 후에는 IP 옵션을 넣어 재실행합니다.
검은 릴 시험을 유지하려면 위 명령에 `--target black-round`를 함께 지정합니다.

이 실행기는 실내 검출·짐벌 시험용입니다. 실제 빨간 풍선의 야외 검출률, 오검출률,
빠른 움직임과 가림, 카메라 노출부터 명령까지의 지연, 물리 회전 방향·정지는 아직 검증되지
않았습니다. 기존 연구의 지름30cm·시선거리40m·HFOV81°·1920px 조건에서는 명목 지름이
약8.4px이므로 현재 최소24px 설정으로는 대상에서 제외됩니다. 이 계산은 실물 거리 측정이
아니며, 최소값을 낮추는 것만으로 원거리 정확도가 확보되지는 않습니다.
원거리 요구가 있으면 원본 해상도를 유지한 관심영역 검출과 실제 표적 픽셀 수를 먼저 확인하고,
복잡한 배경의 오검출에는 풍선 전용 학습 검출기와 추적기의 조합을 비교합니다. 필요하면
광학 화각·표적 크기·관측 거리를 조정합니다. 디지털 확대나 녹화4K 사양을 실제 입력의
광학 정보 증가로 간주하지 않습니다. Ethernet으로 바꾸더라도 지연과 화질은 별도 측정합니다.

종료는 직접 표시창에서 Q/Esc 또는 터미널 Ctrl+C입니다. 영상·bag·스크린샷을 저장하지 않으며
임시 실행 파일은 종료 때 삭제합니다. 기존 설치본을 덮어쓰는 빌드 없이 현재 소스를 사용합니다.
ROS 도메인은 기본187(`BALLOON_USB_DOMAIN_ID`로 변경), localhost 통신입니다.
USB 실행기의 기본 Fast DDS 프로필은 `balloon_locator/config/fastdds_local_video.xml`입니다.
720p BGR 한 장(약2.76MB)보다 작던 기본512KiB 공유 메모리 구간을32MiB로 늘리고,
UDP 인터페이스는127.0.0.1에 한정합니다. Humble의 `ROS_LOCALHOST_ONLY=1`이 작은 기본 SHM을
다시 추가하므로 이 프로필을 선택할 때만 해당 변수를0으로 설정하며, 통신 범위는 XML로 로컬에 제한합니다.
사용자가 지정한 DDS 프로필/환경 파일, 작업 폴더의 `DEFAULT_FASTRTPS_PROFILES.xml`, 다른 RMW는 덮어쓰지 않습니다.
별도 터미널의 RQT/ROS 구독기도 같은 설정을 사용하려면 다음 두 변수를 먼저 설정합니다.

```bash
export FASTRTPS_DEFAULT_PROFILES_FILE="$PWD/balloon_locator/config/fastdds_local_video.xml"
export ROS_LOCALHOST_ONLY=0
```

이 설정은 노트북 내부 ROS 영상 전달을 위한 것이며 카메라 USB/HDMI 연결이나 Ethernet 영상 입력을
수정하지 않습니다. [Fast DDS 공유 메모리 안내](https://fast-dds.docs.eprosima.com/en/2.6.x/fastdds/transport/shared_memory/shared_memory.html)를 참고하세요.
필요하면 `--viewer rqt`로 `/balloon/image_annotated`를 보는 RQT를 열고 창을 닫아 종료합니다.
RQT 창에서 토픽 목록 새로고침을 누른 뒤 `/balloon/image_annotated/compressed`를 선택하고
`Smooth scaling`을 해제합니다. 압축 영상은 목록에 나타난 항목을 직접 선택합니다.
이는 캡처보드·USB 또는 Ethernet 입력 장치 선택과 별개인 RQT 표시 설정입니다.
현재 환경에서 입력은 계속 들어오는데 RQT 표시가 정지한 사례가 있어 기본 표시를 직접 경로로
바꿨으며 현재 기본은 공통 Qt 대시보드입니다. `--no-view`는 표시창 없이 실행합니다.
현재 MacroSilicon HDMI→USB 입력을 좌우반전해서 보려면:

```bash
./tools/run_usb_balloon.sh --mirror-view
```

`--mirror-view`는 대시보드/OpenCV 표시창의 영상과 박스만 함께 반전하고 글자는 정상 방향으로 표시합니다.
ROS 원본·주석 영상, 픽셀 검출, 광학 좌표와 짐벌 명령은 원래 카메라 방향을 유지합니다.
기본 켜짐이며 `--no-mirror-view`로 끕니다. RQT에서는 이 옵션을 지원하지 않고 기본 반전도 꺼집니다.
`/balloon/detections`, `/balloon/usb_status`를 발행하며 `/camera/image_raw`,
`/balloon/image_annotated`, `/balloon/image_annotated/compressed`는 각각 구독자가 있을 때만
전송합니다. 구독자가 없는 JPEG 인코딩도 생략합니다. 시각은 호스트 수신 기준이며
교정값 측정 절차, 전역 NED/GPS 변환, PX4/MAVLink/비행 시스템은 자동으로 활성화하지 않습니다.

GC553로 USB 영상을 확인할 때는 **카메라 HDMI OUT → GC553 HDMI IN**과
**GC553 자체 USB-C → 노트북 USB 3 데이터 포트**를 연결합니다. GC553의 USB는 전원과
영상을 함께 전달합니다. HDMI OUT은 외부 모니터용이므로 노트북 영상 수신에는 필요하지 않습니다.
GC553의 USB-C를 보조배터리에만 연결하면 노트북으로 영상 데이터가 전달되지 않습니다.
일반 USB-C 허브의 HDMI 단자는 출력용이므로 `GC553 OUT → 허브 HDMI → 노트북 USB`로
캡처할 수 없습니다. 전원을 보조하려면 외부 전원을 지원하는 USB 3 허브의 **USB 데이터 포트**에
GC553의 USB-C 데이터 케이블을 연결하고, 허브의 PC 연결선을 노트북에 연결합니다.
허브의 전원 입력 규격과 USB 3 데이터 지원은 제품별로 확인해야 합니다.
별도 HDMI 입력을 지원하는 UVC 캡처 장치는 일반 화면 출력 허브와 구분합니다.
A8의 Ethernet 영상 수신을 사용하면 GC553는 필요하지 않습니다. 실제 영상 품질·지연·연속 수신은
각 경로에서 검증해야 합니다. [GC553 공식 연결 자료](https://storage.avermedia.com/web_release_www/GC553/Small_EN_GC553_DS_20180925.pdf),
[SIYI Ethernet 안내](https://ardupilot.org/copter/docs/common-siyi-zr10-gimbal.html)를 참고하세요.
현재 확인한 GC553는 MJPEG를 지원하지 않아 다음과 같이 NV12 입력을 명시합니다.

```bash
./tools/run_usb_balloon.sh \
  --device /dev/v4l/by-id/usb-AVerMedia_Live_Gamer_Ultra-Video_5312589000469-video-index0 \
  --input-format nv12 --width 1920 --height 1080 --input-fps 25 \
  --process-fps 10 --viewer rqt
```

위 장치 경로는 현재 장치의 일련번호를 포함하며 다른 장치에서는 바꿔야 합니다.
`--input-format` 기본값은 기존 장치용 `mjpeg`입니다. 포맷 선택은 USB 전송 오류를
해결했다는 뜻이 아닙니다. 실제 프레임이 수신돼야 RQT 영상과 검출이 표시됩니다.
`ffplay` 등 다른 캡처 프로그램을 먼저 종료하고 실행합니다.

### A8 Ethernet 연결·좌표·명령 준비

`tools/run_hardware_gcs.sh`의 기본은 RTSP 영상과 픽셀 검출만 확인하는 `preview`입니다.
보정 파일이 없어도 시작할 수 있고, 이 모드는 짐벌 UDP 드라이버를 열지 않습니다.
먼저 `./tools/run_hardware_gcs.sh --check`로 장비 접근 없이 현재 설정을 검사합니다.
실제 실행에는 `./tools/build_workspace.sh`로 현재 작업 폴더의 설치본을 준비합니다.

| 실행 옵션 | 동작 |
|---|---|
| 기본 또는 `--mode=preview` | 원본 영상·검출 확인 |
| `--mode=track` | 신선한 영상·자세와 연속 3개 후보 확인 후 짐벌 추적. 보정 완료 시 좌표도 발행 |
| `--mode=locate` | 실측 보정 조건을 검사한 뒤 NED 좌표 관측. 회전 명령은 비활성 |

추적 기본 설정은 표적 소실 시 정지이며 자동 탐색은 꺼져 있습니다. 명령 상한은 SDK 단위15입니다.
`--check`는 각 모드와 조합할 수 있고, `--config=PATH`·`--no-view`를 지원합니다.
NED 좌표는 미터 단위 지상국 기준이며 GPS 좌표가 아닙니다. 자세·보정·영상 시각이 맞지 않으면
`/balloon/status`에 이유를 표시하고 유효 좌표를 발행하지 않습니다.
USB 시험창과 동시 실행은 차단합니다. 기본 ROS 도메인은189이며 실제 네트워크 설정·장치 연결과
축 방향·거리 정확도는 별도 확인이 필요합니다. [배선·설정·출력 설명](HARDWARE_GUIDE.md#31-ethernet-영상-확인--추적--좌표-관측)을 참고하세요.

### 관측 흔들림과 고정 송신 목표

USB 광학좌표와 ROS NED 추정은 [공통 구체 역투영](balloon_locator/balloon_locator/geometry.py)을
사용합니다. NED 측정 공분산도 같은 투영식을 기준으로 계산하며 UKF의 공분산 갱신은 Joseph
형식으로 수치 안정성을 보완했습니다. 이상적 구체 Gazebo 조건의 오차 감소는 실제 풍선 변형·보정 오차가
해결됐다는 뜻이 아닙니다. 원거리의 부족한 픽셀 수와 기존 불확실도 기준도 그대로 유지합니다.

현재 ROS NED 경로에는 지속적인 표적 ID 선택이 없습니다. 한 프레임에 여러 측정 후보가 들어오면
`ambiguous_targets`로 추정치를 초기화하고 좌표를 보류합니다. 여러 풍선을 하나의 평균 좌표로 합치지 않습니다.
영상 검출 노드는 수신 대기열1개를 사용하고 원본 stamp를 유지합니다. 원본 시각 또는 처리 경과시간이
기본0.5초를 넘으면 추론이 끝난 뒤 결과를 폐기하며 원본 stamp를 유지합니다.
이 유효기간 검사는 모델 실행시간의 강제 제한이 아닙니다.

위치 추정기는 기존 UKF와 이상치/불확실도/신선도 검사를 유지합니다. **추정 좌표가 갱신되는 것과
드론 목표를 바꾸는 것은 별개입니다.** 시뮬레이션은 락한 좌표로 Bézier 경로를 만들고 비행 중
작은 좌표 변동으로 재생성하지 않습니다. 실기체 MAVLink 송신도 승인 시점의 유효 NED 좌표를
복사해 고정하며, 정적 목표의 송신 속도는 0으로 둡니다.

±50cm 흔들림에서도 기존 경로를 유지하는 정책을 사용합니다. 시뮬 임무는 락한 지점에서
1m 이상 벗어난 좌표가 1초 지속되면 기존 중단 절차로 넘어가며, 자동으로 경로를 갈아끼우지 않습니다.
한쪽 끝에서 락하고 반대 끝으로 이동하면 차이가1m가 될 수 있어 이 경계는 그대로 검사합니다.
중심 경로 유지와 지름30cm 풍선에 실제 접촉하는 것은 다른 조건입니다. 흔들림을 무시하면
접촉을 놓칠 수 있고, 현재 구현은 지속 이동에 대한 완만한 자동 재경로 생성 기능이 아닙니다.

- 아래는 실기체 MAVLink **좌표 송신** 정책입니다(시뮬 임무의1초 중단 검사와 구분).
- 고정점에서 1m 미만 변화: 새 추정값을 감시하지만 송신 목표는 그대로 유지합니다.
- 1m 이상 변화: 즉시 송신을 보류하고 서로 다른 신선한 관측에서 0.5초 이상 지속되면 승인을 취소합니다.
- 보정 세대 변경·좌표 만료·허용 불확실도 초과: 송신을 중단하고 취소→재승인해야 합니다.
- 이 값은 초기 운용 기준이며 허용 위치 정확도를 뜻하지 않습니다. 실측 후 YAML의
  `target_drift_tolerance_m`, `target_drift_confirm_sec`로 조정합니다.

UI는 필터 관측 NED와 고정 송신 NED를 분리 표시합니다. 원시 NED를 발행하지 않는 경로에서는
`미제공`으로 표시합니다. USB의 카메라 광학좌표는 전역 NED가 아니므로 경로/송신 승인 버튼이
비활성입니다. Ethernet UI의 승인은 좌표 송신만 요청하며 기체의 이륙·정지를 보장하지 않습니다.
RTSP 원본 해상도와 보정은 유지하고 화면만 720p 수준으로 표시합니다. 원본을720p로 바꾸면
그 해상도에서 측정한 카메라 보정값도 필요합니다. 시뮬레이션 비행 버튼과 실기체 좌표 송신 버튼은
같은 화면 구성 안에서 모드별로 구분합니다.

### 기존 Gazebo/PX4 시뮬레이션

아래 경로는 검증에 사용한 기존 빌드입니다. 다른 PC에서는 실제 빌드 경로로 바꾸거나 `./tools/build_px4.sh`로 기본 `external/PX4-Autopilot` 빌드를 준비합니다.

```bash
cd /home/xogus/px4_ros2/.upstream/main/ground
export BALLOON_PX4_ROOT=/home/xogus/PX4-Autopilot
export BALLOON_PX4_PLUGIN_DIR=/home/xogus/ros2_rm/standalone/fixed_path_demo/.runtime_px4/gazebo_plugins
./tools/build_workspace.sh
./tools/run_gazebo.sh
```

UI에서 탐색 시작 → 좌표 확인 → 락·경로 미리보기 → 발사 순으로 사용합니다. UI/RViz 디자인과 두 카메라 관측은 유지했습니다. 영상 조향은 시간 동기화 검증 전까지 비활성화 상태입니다.

반경50m 원 **안**·지면 위5~20m에 빨간 풍선을 무작위 배치하고, 가상 짐벌로
360° 수평 순찰과 고도별 탐색을 하려면 다음 인수를 사용합니다. 아래 명령은
GPU YOLO를 명시하며, 지상 카메라의 원본 영상은1080p입니다.

```bash
./tools/run_gazebo.sh random_target:=true target_radius:=50 \
  target_height_min:=5 target_height_max:=20 patrol_mode:=true \
  sway_amplitude:=.5 sway_period:=3 camera_profile:=a8_mini_1080p \
  detector_backend:=yolo_opencv \
  detector_python:=/home/xogus/.venvs/balloon-cu128/bin/python \
  yolo_model_path:=/home/xogus/balloon/best.pt yolo_class_id:=0 \
  yolo_device:=0 yolo_acquisition_tiles:=true rviz:=false
```

`target_seed`를 생략하면 실행마다 위치를 다시 뽑고, 지정하면 같은 위치·흔들림을 재현합니다.
수평 반경과 카메라에서 풍선까지의 사선 거리는 다릅니다. `sway_amplitude:=.5`는 중심에서
좌우 각각50cm입니다. 시뮬 짐벌의 연속360° 회전은 실제 A8 mini의 회전 한계를 검증한 결과가 아닙니다.
멀리 있는 풍선에 탐지 박스가 생겨도 최소 픽셀·좌표 불확실도·신선도 기준을 통과해야 락과 발사가 가능합니다.

**시뮬 자동 출격**은 위 명령에 `patrol_auto_launch:=true`를 추가합니다. 시뮬10초부터 순찰하고,
유효 좌표가 잡히면 기존 락·계획·출발 검사를 거쳐 한 번만 비행합니다. 기본값은 수동이며,
자동 모드에서 중단·락 해제·초기화를 요청하거나 실행이 실패하면 자동 재출발하지 않습니다.
UI와 `/jol/static_flight/status`에서 임무 상태를 확인할 수 있고, 자동 진행 상태는
`patrol_auto_state`로 발행합니다. `target_seed:=2124`는 이번 시험의 가까운 위치(사선 약7.84m)를
재현하는 인수이며, 임의의50m 배치에서 비행 가능한 좌표가 나온다는 뜻은 아닙니다.

약7픽셀 관측으로 원거리 비행을 비교하는 **저신뢰 좌표 실험**은 위1080p 순찰 명령에
`coarse_range_experiment:=true`를 추가합니다. 기본값은 꺼짐이며 표준 시뮬 mission에서만
허용합니다. 이 옵션은 최소 지름6px·위치 표준편차5m까지 허용하고, 원래 공분산은 그대로
전달합니다. 정확도를 높이는 옵션이 아니며 실물 설정에는 적용하지 않습니다.
UI에 원거리 실험·접촉 미검증을 표시하고 상태·계획에 `coarse_range_experiment`,
`contact_valid=false`를 기록합니다. 출발 전에는 서로 다른 영상의 중앙 관측이3초 동안
이어지고, 거리 변화2m 이내·횡방향 변화1m 이내로 안정되는지 확인합니다.
비행 중에는 잠금 당시 카메라→목표 방향을 기준으로 거리 방향의 변화만 공분산에 따라
1~5m까지 허용합니다. 횡방향 허용은1m이며, 목표 좌표·경로·공분산은 다시 쓰지 않습니다.
이는 공통 측정 오차를 포함한 운용 허용폭으로, 통계적1σ 검정이나 접촉 정확도 보증이 아닙니다.
실제 표적이 거리 방향으로 그만큼 이동한 경우도 구별하지 못할 수 있습니다.
좌표 신선도·중앙 정렬·비행영역·ID·보정 버전 검사는 유지하고, 유실이나 허용폭 초과가
1초 지속되면 중단합니다. 기본 모드의 모든 방향1m 기준은 그대로입니다.
현재 거리/횡방향 편차와 허용폭은 임무 상태의 `coordinate_consistency`에서 확인합니다.
같은 약50m 배치는 `target_seed:=145`로 재현하며, 자동 비행에는 위의
`patrol_auto_launch:=true`도 필요합니다. 추정 좌표의 가상 게이트를 통과하더라도 실제
풍선 접촉 성공은 별도로 평가해야 합니다.

경로·운동 제한은 [`stl_pacer_quad.json`](balloon_locator/config/stl_pacer_quad.json)에서 설정합니다. 기본 게이트는 1.2m 사각 영역이며 30cm 풍선 자체와 구분합니다. 출력은 종료 시 삭제하는 임시 디렉터리를 사용합니다. `static_output:=/절대경로`를 명시하면 보존합니다.

경로의 속도·가속도·저크 상한은 8m/s·5m/s²·12m/s³, 수직 이륙 최소시간은 3초, 곡선 접속 상승속도는 0.8m/s입니다. `MPC_TILTMAX_AIR=89`로 기존 25° 제한을 확장했습니다. [PX4 v1.17의 89° 수치 상한](https://github.com/PX4/PX4-Autopilot/blob/d6f12ad1c4f70ad3230afd7d86e971421e02fef4/src/modules/mc_pos_control/multicopter_position_control_limits_params.c)을 의미하며 실제 기체 기울기는 경로·피드백이 결정합니다. 이 설정은 시뮬레이션용이며 실기체 파라미터 파일은 변경하지 않았습니다.

경로 제어만 분리해 재현하려면 기존 망원 조건을 명시합니다. 이 조건의 비행 성공을 A8 mini에서의 성공으로 해석하지 않습니다.

```bash
./tools/run_gazebo.sh camera_profile:=telephoto_reference
```

이전 대조 비행은 최대 6.88m/s·11.43°, 추종 RMS 0.233m·최대 0.505m로 가상 게이트 통과와 5초 대기를 확인했습니다. 당시 새 속도의 중단·복귀 재시험은 좌표 신선도에 따른 발사 거부로 미완료였습니다. 이 기록을 이후 변경된 전체 소스의 재검증 결과로 해석하지 않습니다.

## 별도 테일시터 실험

```bash
./tools/run_gazebo.sh mode:=pymav experimental_tailsitter:=true target_range:=90.0 target_height:=40.0 target_azimuth:=0.0 ui:=false rviz:=false
```

미측정 공력을 사용하는 이전 실험 경로입니다. 기본 멀티콥터의 검증 결과나 실기체 성능 근거로 사용하지 않습니다. 기존 `plots/` 그림도 과거 결과이며 이번 검증에서 새로 생성한 자료가 아닙니다.
