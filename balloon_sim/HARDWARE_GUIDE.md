# 🛠️ 실기체(Hardware) 전환 및 운용 가이드 (`balloon_sim`)

본 문서는 기존 구현의 구조와 설정 예시를 기록합니다. **실기체 운용 준비가 완료됐다는 검증 문서가 아닙니다.** 실제 FC 모델·펌웨어 버전·카메라 교정은 미확인이고, 온보드는 라즈베리 파이로만 식별된 상태입니다. 아래 실행 예시와 파라미터를 실기체 운용 승인으로 해석하지 마세요.

현재 구성은 **노트북↔기체 Raspberry Pi는 텔레메트리**, 카메라는 유선 연결입니다. PX4 사용은 사용자 추정이며 실제 FC는 아직 없습니다. 아래 SiK 도식은 별도 legacy 구현 예시입니다. 새 MC 연결부는 경로 전체·원본 관측시각·해시 승인·명시적 START/STOP을 사용합니다. USB UI→SSH 배포→모의 RF/FC 연결은 검사했지만 실제 Pi/RF/FC를 함께 사용하는 실행은 미검증입니다.

현재 카메라 준비 작업은 영상 확인·짐벌 추적·좌표 관측을 단계별로 실행합니다. 기본 `preview`는 보정 없이 원본 영상과 픽셀 검출을 확인하며 UDP 짐벌 드라이버를 시작하지 않습니다. `track`을 명시해야 회전 명령을 허용하고, `locate`와 MAVLink 브리지는 실측 보정 조건이 충족돼야 시작합니다. 아래의 드론 연동은 별도 기존 실험 경로입니다. 승인 표시와 프로세스 종료만으로 비행·물리 정지 완료를 확인할 수 없습니다. 실행기는 현재 소스의 설정을 먼저 검사하며, 실행에는 현재 `balloon_sim/install`의 패키지를 사용합니다.

현재 기본 Gazebo 경로는 MC의 3m 수직 이륙·3차 Bézier 추종입니다. 아래 테일시터 온보드 구조는 별도 실험 코드이며 같은 비행 경로로 검증된 것이 아닙니다. 촬영 시각 없는 16바이트 영상 패킷을 최신 자세와 결합하는 LOS/PN 종말 조향은 제거했습니다. 검출 수신은 유지하지만 비행 좌표를 보정하지 않으며, 지상 좌표가 만료되면 신선한 영상이 있어도 진행하지 않습니다. 복구에는 영상 원본 시각·동기화된 자세 이력·카메라 보정과 새로운 패킷 계약이 필요합니다.

---

## 1. 지상국과 별도 legacy 온보드 경계

아래 왼쪽 지상국이 현재 영상·추적·좌표 준비 대상입니다. 오른쪽은 보존한 테일시터 실험 코드이며,
기본 MC 시뮬레이션을 실기체로 실행하는 구성이 아닙니다. USB 입력은 [USB 실행 안내](README.md#실제-a8-mini-hdmiusb-풍선-추적)를 사용합니다.

```mermaid
flowchart LR
    subgraph GCS["지상 관측 시스템 (Ground PC, ROS 2 Humble)"]
        S1["SIYI A8 mini 카메라/짐벌\n(RTSP 8554 / UDP 37260)"] --> S2["siyi_camera_node\nsiyi_gimbal_node"]
        S2 --> S3["balloon_detector_node\n(OpenCV 윤곽 측정 / 선택 YOLO 후보)"]
        S3 --> S4["gimbal_tracker_node\n(track 모드에서 확인된 표적 추적, 자동 탐색 기본 꺼짐)"]
        S4 -->|"/gimbal/cmd_rate"| S2
        S3 --> S5["balloon_locator_node\n(구체 역투영 + 6차원 위치/속도 필터)"]
        S5 --> S6["hardware_ui\n(공통 Qt 화면 / 좌표 송신 승인·취소)"]
        S5 & S6 --> S7["mavlink_bridge_node\n(/dev/ttyUSB0, 10Hz COMMAND_INT)"]
    end

    subgraph Air["별도 legacy 테일시터 온보드 (실물 비행 미검증)"]
        A1["노즈콘 USB 카메라 (/dev/video0)"] --> A2["onboard/detector.py\n(UDP 127.0.0.1:15760, 16B)"]
        S7 ==>|"SiK 900MHz 라디오\n(MAV_CMD_USER_1, 10Hz)"| A3["onboard/tailsitter_onboard.py\n(실험용 자세/추력 제어, 종말 영상 조향 비활성)"]
        A2 -->|"검출 수신만"| A3
        A3 ==>|"UART / USB\n(SET_ATTITUDE_TARGET 50Hz)"| A4["PX4 FCU\n(실물 기종·펌웨어·airframe 미확인)"]
    end
```

---

## 2. 지상 관측 시스템(Ground Station) 설정 체크리스트

현재 이 노트북의 USB 영상·짐벌·Pi 통신 지상 시험은 **`balloon-station` 한 명령** 또는
앱 목록 **풍선 관제**로 시작한다. 자동 연결 점검과 UI 순서는
[실기체 UI로 시작하기](README.md#실기체-ui로-시작하기)를 따른다.
아래 Ethernet·legacy 온보드 명령들을 USB 실행과 동시에 켜지 않는다.
Pi 원격 점검은 실행에 쓰는 같은 Python에서 NumPy·pySerial·pymavlink와 MAVLink v1/v2
common을 실제 import한다. 누락 시 모듈 이름을 표시하고 준비 실패로 처리한다.
이는 의존성 확인이며 FC 연결이나 Pi의50Hz 실행 성능을 증명하지 않는다.

2026-12-03 사용자 확정으로 현재 FC는 없으며, 출발점은 카메라 정면 약3m·회전중심보다
약1m 아래의 수동 값 `[3,0,-1]m`을 쓴다. 카메라 교정·유효 관측이 확보되면 GPS/FC 없이
로컬 경로를 표시한다. Pi SSH/RF 연결 확인은 FC 위치 수신을 뜻하지 않는다.
**드론 출발** 버튼은 명시적인 `--execution-config`가 있을 때 새 MC 실행기에 연결된다.
기본 실행은 이 설정이 없어 출발이 비활성이다. FC와 교정값만 추가하면 비행되는 완성 상태가 아니다.
출발 클릭 시에는 5.5배 확정 락과 0.5초 이내 실제 검출·좌표 관측을 다시 확인한다.
현재 UKF 관측도 경로를 만든 교정·프로필·좌표계와 일치해야 하며, 예측 박스로 출발하지 않는다.
이미 확정된 락은 짧은 미탐 뒤 3프레임을 재확인하는 동안 기존 경로를 유지한다.
마지막 확정 관측에서 2초가 지나면 3배로 돌아가고 줌 세대 변경으로 실행을 취소한다.
유실 중 경로를 유지하는 동작은 새 출발 승인이나 현재 풍선 위치의 정확도 보증이 아니다.
출발 클릭 때 현재 UKF의 카메라 기준 NED와 준비 시 고정한 목표 NED도 비교한다.
기존 표준 시뮬·좌표 브리지와 같은 **3차원 차이 1m 미만**에서만 출발을 허용하며,
경로·목표·원본 관측시각을 자동으로 바꾸지 않는다. 정확히 1m도 보류하므로
중심에서 ±50cm 흔들리는 풍선의 양 끝은 이 경계에 걸릴 수 있다.
출발 요청 이후에는 서로 다른 유효 관측에서 1m 이상 차이가 측정시각·수신시각 양쪽으로
0.5초 지속되면 기존 STOP/LAND 절차를 요청한다. 단발 이상 뒤 새 정상 관측이면 경로를 유지한다.
광학 추적이 살아 있어도 마지막 유효 UKF 일치 관측의 나이가 2초가 되면 중단하며,
중복·역순·기한 뒤 관측으로 마감을 연장하지 않는다. ROS 나이와 수신 지연을 더한 보고 나이 중
큰 값을 사용하므로 짐벌의 3배 복귀보다 STOP이 먼저 올 수 있다. 실제 노출시각 교정은 별도다.
신선한 Pi 감속·복귀·착륙 상태에서는 풍선 유실만으로 그 절차를 취소하지 않는다.
사용자 정지·FC 상태·실행 설정 감시는 계속한다. 자동 재계획·기체 카메라 최종 접근은 아직 미완료다.
**상세 → 통신 시험 → 시험 경로 준비 → 모의 출발**에서는 합성 시작점/목표로
경로 표시·출발 대기·모의 출발/정지 ACK까지 검사할 수 있다. 실제 임무와 분리한다.

카메라 전원 ON을 초기 로컬 원점으로 삼는다는 사용자 기준은 위경도 자동 획득과 다르다.
카메라 회전중심을 `(0,0,0)`으로 두며, 수동 출발점은 지면/FC HOME을 측정한 값과 구분한다.
현재 코드는 카메라의 정확한 전원 인가 시각을 감지하거나 그 순간 GPS를 얻지 않는다.
지상 원점을 카메라 아래에 정했다면 카메라 회전중심은 `[0,0,실측 설치높이]`이고,
회전중심 자체를 원점으로 정했다면 지면의 Z가 음수가 된다.
두 정의를 섞지 않고 `home_world`, `ned_reference.origin_world`,
`cam_height_above_home_m`을 같은 현장 측량 기준으로 채운다.

현재 USB의 프레임별 광학 XYZ는 UKF 글로벌 좌표가 아니다. `--field-profile`을 지정하면
동일 프로세스에서 기존 `balloon_locator_node`의 위치·속도 6상태 UKF를 연결한다.
공통 JSON의 교정파일·지름·축/영점·수동 출발점과 실제 파일 해시로 revision을 묶으며
불일치 관측은 거부한다. 프로필을 생략한 기본 영상 시험에는 UKF를 자동으로 넣지 않는다.
예시는 `balloon_locator/config/field_station.template.json`이며 미측정 값은 `null`이다.
`camera.verified`는 실제 교정 확인 전에는 false를 유지한다.
수동 출발점의 근사 오차가 UKF 풍선 공분산에 포함됐다고 해석하지 않는다.
기존 `geo.py`의 위경도 변환은 구면 평면 근사이고 WGS84 타원체 정밀 변환이 아니므로,
접촉 정확도는 독립 측량과 타원체 기준의 오차 비교로 확인해야 한다.

실측 값은 다음 순서로 확보한다.

1. **광학 교정:** 현재 1920×1080 입력과 5.5배를 고정하고, 한 칸 크기를 잰 평평한 체커보드를
   화면 여러 위치·거리·기울기에서 촬영해 OpenCV/ROS 교정 도구로 K/D/R/P YAML을 만든다.
   원본 `/camera/image_raw`를 사용하며 좌우반전된 UI 화면은 사용하지 않는다.
   현재 패키지에는 YAML 로더만 있고 ROS `camera_calibration` 실행 패키지는 미설치다.
   현재 단일 교정파일 구성에서는 3배는 시각 추적, 5.5배는 거리·좌표 측정에 사용한다.
2. **현장 기준:** 실제 풍선 지름, 카메라 회전중심 위치·높이·정면 방위와 짐벌 축/영점을 측정한다.
   책상에서 위치 표시만 시험할 때는 줄자로 잰 공통 원점 기준 기체 시작점을 사용할 수 있으나,
   이를 GPS나 FC 위치 추정값으로 표시하거나 실제 비행 조건으로 승격하지 않는다.
3. **기체 위치:** FC↔Pi의 실제 USB/UART와 펌웨어를 확인한 뒤 새 MC 연결부에서는
   `HEARTBEAT`, `EXTENDED_SYS_STATE`, `ODOMETRY`의 실제 수신을 확인한다. 위치·속도는
   같은 ODOMETRY의 local NED 값이며 boot 시각·reset counter로 기준 변경을 감지한다.
   `LOCAL_POSITION_NED`만으로는 이 reset 정보를 얻을 수 없다. 글로벌 좌표 대조에는
   `GLOBAL_POSITION_INT`, `HOME_POSITION` 및 전역 원점도 별도로 수신·검증한다.
   local NED의 EKF 원점, HOME, 카메라 원점은 자동으로 같지 않으므로 공통 좌표계로 변환한다.
   텔레메트리 모뎀·Pi 자체가 GPS 위치를 생성하지 않는다.
4. **적용·대조:** `balloon-station --field-profile /절대경로/field_station.json`으로 공통 설정을
   적용한다. 임무 설정의 `plan_options`에는
   controller_profile, max_speed, max_acceleration, max_jerk, takeoff_height, standoff,
   target_is_virtual_waypoint, target_is_pass_through_gate를 명시한다. 시뮬용 8m/s 설정을
   실기체 기본값으로 자동 적용하지 않는다. 알려진 거리/방향의 실제 풍선으로
   좌표 오차를 확인한 뒤 실측 경로 준비를 검증한다. 예시값만 넣어 유효성 검사를 통과시키지 않는다.

**경로 준비 → Pi 경로 확인**은 수동 출발점부터 관측 표적 근처까지 계산한 전체 Bézier 곡선과
시간 계수를 전달한다. Pi가 로컬 좌표계·출발점·표적·프로필·원본 관측시각·SHA256을 확인해
ACK한 뒤 UI의 `--hold` 모드에서 commit부터 최대30초 보관한다. 매1초 신규 keepalive로
동일 nonce/경로 해시를 확인하고 Pi monotonic 기준4초 유실 시 데이터와 승인을 폐기한다.
중복 요청은 lease를 갱신하지 않고, 취소/만료 뒤 같은 세션은 재활성화하지 않는다.
UI는3.5초 새 ACK가 없으면 보관 표시를 철회한다. 취소 ACK를 받으면 `Pi 폐기 확인`,
받지 못하면 `해제 미확인`으로 구별한다. 전체 점검 상한120초 때문에 긴 업로드 뒤 대기는
30초보다 짧을 수 있다. CLI의 기본 단발 수신 검사는 유지한다.
UI의 **정지/락 해제**도 카메라 응답을 기다리지 않고 Pi 보관을 취소한다.
Pi 폐기 확인과 실제 짐벌의 정지 확인은 서로 다른 응답이다.
`flight_ready=false`, FC 위치 미관측을 유지하며 START/ARM/비행 메시지가 없다. 0.5초 관측 승인 만료 후에도 고정 경로의 전달 확인은 가능하지만
원본 관측시각을 새 시각으로 바꾸지 않는다. 줌/세션이 바뀌면 이전 경로와 전송을 취소한다.
템플릿의 표적3m 전방 정지는 지상 경로 초안의 종료점이며, 내장카메라 인계·종말 접근이나
현재 드론의 수행 능력을 검증한 값이 아니다.

개발 중인 MC 연결부는 `field_execution.py`의 실행 판단과
`field_fc_link.py`의 `drive_execution`을 사용한다. 이미 열린 전용 연결에서 유효한 FC
관측으로 생성된 epoch에 경로 승인을 묶으며, 새 연결·재부팅·원점 변경 뒤에는
기존 승인을 재사용하지 않는다. P/V/A는 동일 곡선의 local NED 값을 그대로 송신하고
jerk는 경로 제한 검사에 사용한다. MAVLink 위치 명령에는 jerk 필드가 없다.
송신은 전체 바이트 수가 확인되는 USB/UART writer만 지원하며, 반환값이 없는 일반
pymavlink UDP writer는 성공으로 간주하지 않는다. ACK와 이후 실제 상태는 따로 확인한다.

별도 개발용 `station_execution.py`는 `ExecutionSession`으로 곡선 수신→실제 FC epoch
결합→명시적 승인 해시의 START→50Hz PVA→STOP을 연결한다. 기존 UI의 수신 확인 통로
(TUNNEL 32769)와 실행 통로(32770)는 분리된다. 업로드 ACK는 곡선 수신 확인이며 출발
가능 여부는 별도 status/approval 응답으로 판단한다. 오류 ACK는 순번을 소비하지만
시간초과 재시도·중복 패킷은 임대를 갱신하지 않는다. 준비 대기는 최대30초이고 실행 중에는
4초 무선 임대를 적용한다. 중단·TERM/INT/HUP·무선 유실 후에도 FC 루프를 유지하며,
실제 ACK와 이후의 새 착륙·무장 해제 상태가 확인돼야 종료한다. ACK만으로 착륙했다고
표시하지 않는다. 기준 유실 후에는 LAND를 시도하며 임무 성공으로 표시하지 않는다.
같은 FC 연결·부팅의 연속성과 새 착륙·무장 해제 관측을 확인하면 중단/실패로 종료할 수 있다.

서비스는 초기 `GPS_GLOBAL_ORIGIN` 응답과 별도 요청 ACK를 확인한다. 비행 중 추정기
reset은 같은 원점·연속 부팅·제한 이내 위치/속도 변화가 확인되는 경우 한 번만 재검증한다.
그동안 최대0.1초 새 PVA와 도착 판정을 보류하며, 통과하면 원래 경로 시각을 이어간다.
총 PVA 송신 간격0.2초에 해당하는 이동량까지 기존 시작/도착 허용오차 안에 들어야 한다.
원점 변경·추가 reset·시간 초과·큰 변화는 승인을 폐기한다. STOP과 RF 임대 만료도
검증 대기 중 그대로 적용한다. 동일 원점은 reset이 yaw만 바꿨다는 증거가 아니며,
이 처리가 실제 기체의 순간 가속도 연속성을 보장하지 않는다. 원점 응답이 없으면
출발 준비를 완료하지 않으며, 원점 수신이 지상 카메라 교정을 대신하지 않는다.

설정 검사만 하려면 현재 소스가 설치된 환경에서 다음 명령을 사용한다. 이 기본 호출은
장치를 열지 않는다. 설정에는 `schema_version: 1`, 일치하는 `field_profile_revision`,
명시된 `reference`/8개 `limits`, 각각의 `fc`/`radio` 직렬 장치와 baud가 필요하다.
`reference`는 FC 원점·북쪽 방향·지면 높이·revision·확인 선언을 요구하며 `fc_epoch`는
직접 입력할 수 없다. `fc`에는 FC와 송신자의 system/component ID도 명시한다.
카메라 원점이나 수동 출발점을 측정한 FC 기준으로 자동 승격하지 않는다.

```bash
python3 -m balloon_locator.station_execution --config /절대경로/실측_실행설정.json
```

완전한 필드 목록은 [`field_execution.template.json`](balloon_locator/config/field_execution.template.json)에
있다. 이 파일은 미측정 `null`과 `verified=false`를 포함하므로 그대로 실행하면 거절된다.
템플릿을 별도 현장 파일로 복사한 뒤 다음 순서로 작성한다.

1. 카메라 프로필과 5.5배 교정을 먼저 준비한다. `balloon-station --field-profile /절대경로/field_station.json --check`의
   `field_profile_revision`을 실행 설정에 복사한다. 프로필이나 교정파일을 수정하면 다시 확인한다.
2. `reference.origin_world`에는 **FC의 local NED 원점이 카메라 World 좌표에서 어디인지** 측정한 XYZ[m]를 넣는다.
   `north_yaw_world_rad`는 같은 World 기준의 FC 북쪽 축 방향[rad], `ground_z_world_m`는 같은 기준의 지면 Z[m]다.
   근사 드론 출발점 `[3,0,-1]`이나 카메라 전원 ON을 FC 원점 측정으로 대신하지 않는다.
   `reference_revision`에는 측정 버전을 적고, 실제 기준 확인 후에만 `verified=true`로 바꾼다. `fc_epoch`는 런타임 관측값이므로 입력하지 않는다.
3. 아래 제한값을 정하고 카메라 프로필의 경로 설정과 맞춘다. 계획 속도·가속도·jerk가 실행 상한을 넘으면 경로가 거절된다.
4. `fc`에는 **Pi에서 보이는 FC 전용 직렬 장치**와 설정 baud, 실제 heartbeat의 system/component ID를 넣는다.
   `sender_system`/`sender_component`는 이 제어 연결의 송신 ID이며 FC와 같은 ID 쌍을 사용하지 않는다.
   `radio`에는 **Pi 텔레메트리의 장치/baud**를 넣는다. 노트북 텔레메트리는 `BALLOON_TELEMETRY_DEVICE`/`BALLOON_TELEMETRY_BAUD`로 별도 지정한다.
   현재 사전 점검은 CH340 USB와 `/dev/serial/by-id/...` 또는 `/dev/ttyUSB숫자` 경로를 대상으로 한다.

| `limits` 필드 | 의미·단위 |
|---|---|
| `max_speed` | 경로 속도 상한 [m/s] |
| `max_acceleration` | 경로 가속도 상한 [m/s²] |
| `max_jerk` | 경로 jerk 상한 [m/s³] |
| `horizontal_limit_m` | FC 원점 주위 경로 수평 범위 [m] |
| `height_limit_m` | `ground_z_world_m` 위 경로 높이 상한 [m] |
| `start_tolerance_m` | 실제 FC 위치와 경로 시작점 사이 허용거리 [m] |
| `arrival_tolerance_m` | 경로 종점 도달 허용거리 [m] |
| `max_target_age_s` | 출발 판단에 허용할 원래 목표 관측의 최대 나이 [s] |

모든 제한은 양의 유한값이어야 한다. 값은 기체 성능·현장 조건으로 정하며 시뮬 시험값을 자동으로 적용하지 않는다.
아래 두 파일 검사도 장치를 열거나 UI를 실행하지 않는다. exit0은 설정 검증이며 실측·연결 성공 증거가 아니다.

```bash
balloon-station --field-profile /절대경로/field_station.json --execution-config /절대경로/field_execution.json --check
```

실제 장비 연결 후에는 같은 명령에서 `--check`만 빼서 UI를 연다. **연결 점검 → 순찰/추적 → 좌표 락·5.5배 → 경로 준비 → Pi 실행 경로 준비**를 진행한다.
새 FC 상태와 좌표 기준이 확인돼 **드론 출발**이 활성화돼도, 그 버튼을 누르기 전까지 출발은 요청되지 않는다.
이번 준비 단계는 그 직전까지이며 현재 실제 FC·현장 교정 검증은 미완료다.

실제 서비스는 `--serve --execute --nonce`를 모두 지정해야 포트를 연다. 선택 FC의
heartbeat 이후 ODOMETRY 30Hz·EXTENDED_SYS_STATE 5Hz와 GPS_GLOBAL_ORIGIN의 변경
알림을 요청한다. HEARTBEAT는 PX4의 기본1Hz 송신을 받으며 간격 변경을 요청하지 않는다.
설정 요청 성공은 실제 수신 증거가 아니다. ODOMETRY가 0.3초 넘게 끊기면 기존 승인을
폐기한다. RF 출력은 최대4096B 비차단 큐를 사용해 무선 대기가 FC 루프를 막지 않게 한다.
관측 공백으로 FC 부팅 연속성까지 잃은 세션은 데이터가 돌아와도 자동 재승인하지 않는다.
정상적으로 승인·관측된 OFFBOARD 비행 중 **ODOM만 유실**된 경우에는 종료 전용 검사를
사용한다. 같은 열린 FC 연결에서 LAND 수락 ACK, 식별자가 일치하는 새 PING 응답,
그 응답 이후의 새 ODOM·착륙 보고와 1초 이상 간격의 무장 해제 heartbeat가
필요하다. 이전 좌표·승인·부팅 연속성 플래그는 무효로 유지하며, 이 검사는 DISARM이나
재출발을 허용하지 않는다. PING만으로 명령 실행·착륙을 확인한 것으로 취급하지 않는다.
PX4의 착륙 후 UNINIT 상태는 다음 출발 사전점검 실패를 뜻할 수도 있어 종료 후보에서는
상태0/3과 OFFBOARD/AUTO.LAND/POSCTL을 함께 검사한다. 초기 기본 MANUAL은 제외하며
모드값 자체를 착륙 증거로 쓰지 않는다. 최초 좌표 기준 생성·출발의 STANDBY 조건은 유지한다.
검사 중에는 fresh 착륙·무장 해제 상태일 때만 LAND 재전송을 잠시 보류한다.
PING 무응답·부정 상태에서는 새 LAND 확인이 필요하고, 연결/수신 오류·부팅 시각 역전·
다른 identity/frame·미해결 출발 명령·명령 오류는 자동 종료 복구를 차단한다.
UI의 **FC 부팅 연속성 미확인 · 종료 보류**는 종료 증거가 아직 부족하다는 뜻이며,
착륙·모터 정지를 확인했다는 뜻이 아니다. 장비 교체/재연결 후 복구는 이 절차에 포함하지 않는다.
UI를 닫거나 STOP을 반복하는 것으로 기존 Pi 서비스와 승인이 초기화되지는 않는다.
서비스는 격리 PTY와 모의 FC에 더해 실제 PX4 SITL로 검사했다. **실물 FC/Pi/RF,
Pi의50Hz 성능은 미검증**이다.
USB UI 출발 버튼·SSH 임시 배포는 `--field-profile`과 `--execution-config`를 명시한
경로에 연결했다. 소프트웨어 연결 검사와 현장 장비 검증은 별개이며,
기본 `balloon-station` 동작은 준비·관측 범위다.
SSH 실행기는 Pi의 초기 의존성·직렬 포트 열기 결과를 최대8초 동안 확인한다.
초기 오류는 원인을 UI에 전달하고, 초기화 확인만으로 FC 위치나 출발 가능을 승인하지 않는다.
초기화 이후 Pi 제어 루프는 SSH와 독립적으로 유지되며, 시작 확인 실패로 강제 종료하지 않는다.
중단 요청 후 실제 종료를 확인하지 못하면 UI에 미확인으로 남긴다.
2026-12-03 실제 PX4 SITL에서는 FC 관측 시작점 기준 전방5m·위3m의 합성 목표로
START→경로 추종→복귀→착륙→관측 후 DISARM→종료를 확인했다. 카메라/풍선 탐지부터
시작한 전체 실물 임무나 RF 시험은 아니다. 후속 반복에서는 계획 종료 뒤8.23초를 더
기다렸다. 추정 위치는 허용범위였지만 추정 속도가 약7.23초 뒤 기준을 통과하고1초를
유지했다. 독립 GT로 같은 조건을 평가하면 약6.25초여서 실제 위치 수렴과 추정 속도
편차가 함께 영향을 줬다. 도착 기준을 완화하거나 GT를 제어 입력으로 쓰지 않았다.
또한 운영용 CLI·클라이언트와 실제 PX4를 가상 직렬로 연결한 시험에서 신규 RF 요청을
끊자 약4.02초 뒤 LAND를 요청했다. 새 착륙·무장 해제 관측 후 서비스 exit0을 확인했고
LAND 이후 PVA 송신은0개였다. 이 시험은 실제 무선 지연·손실이나 Pi 성능을 재현하지 않는다.
명시 STOP도 실제 PX4 SITL에서 착륙·무장 해제 후 서비스 exit0까지 확인했다.
수정 전 ODOM만1초 누락시킨 trial11은 착륙·자동 무장 해제 뒤에도 종료 보류가 유지됐다.
시험 도구로 정리한 결과이며 서비스 정상 종료나 관측 유실 복구 완료로 취급하지 않는다.
종료 검사에 STANDBY를 요구했던 중간 수정의 trial12도 실패했다. PX4가 착륙·무장 해제
후 다음 출발 사전점검을 통과하지 못해 UNINIT을 보고했기 때문이다. 종료 조건에서는
위의 새 정지 관측을 확인하며, 최초 출발 조건과 이전 승인 무효화는 유지한다.
trial13은 종료 가능 상태에 도달했지만 옛 START 요청을 거절할 때 원래 실패 사유를
덮어쓰는 문제로 실패했다. 이 사유 보존까지 수정한 trial14에서는 ODOM30개를1초
누락시킨 뒤 약0.30초에 LAND, 실제 착륙·자동 무장 해제와 새 종료 관측 후 서비스의
자체 exit0을 확인했다. 옛 START 거절·원래 실패 사유 유지·pose 무효·LAND 뒤 PVA0도
확인했다. 결과는 `failed/FC_feedback_or_reference_lost`이며 임무 성공이나 자동 재출발이 아니다.

근거: [OpenCV 4.10 카메라 교정](https://docs.opencv.org/4.10.0/dc/dbb/tutorial_py_calibration.html),
[PX4 위치 추정 원점](https://docs.px4.io/main/en/advanced_config/tuning_the_ecl_ekf#precisions-about-the-position-output),
[MAVLink ODOMETRY](https://mavlink.io/en/messages/common.html#ODOMETRY),
[MAVLink PING](https://mavlink.io/en/services/ping.html),
[MAVLink local NED 명령](https://mavlink.io/en/messages/common.html#SET_POSITION_TARGET_LOCAL_NED).

지상국 설정 파일은 [`balloon_locator/config/balloon_locator.yaml`](balloon_locator/config/balloon_locator.yaml)에 정의되어 있습니다. 현장에서 비행 전 아래 항목을 반드시 실측하여 기입해야 합니다.

| 파라미터 섹션 | 파라미터 키 | 설명 및 현장 입력 방법 |
| :--- | :--- | :--- |
| `siyi_camera_node` | `rtsp_url` | SIYI A8 mini RTSP 주소 (기본 `rtsp://192.168.144.25:8554/main.264`) |
| `siyi_camera_node` | `calibration_file` | 체커보드 캘리브레이션 YAML 파일 경로 (`1920×1080` 해상도 일치 필수) |
| `siyi_gimbal_node` | `enable_control` | 기본 `false`. 통합 실행기의 `--mode=track`만 `true`로 설정하며 관측 모드는 회전·줌·센터 명령을 차단 |
| `balloon_locator_node` | `calibration_valid` | 위 보정 및 축 부호 확인 완료 후 `true`로 변경 |
| `balloon_locator_node` | `balloon_diameter_m` | 실제 불어놓은 풍선의 지름 `[m]` (예: `0.30`) |
| `balloon_locator_node` | `base_heading_deg` | 짐벌 `yaw = 0°`가 가리키는 진북(또는 자북) 기준 방위각 `[deg]` |
| `gimbal_tracker_node` | `enable_search` | 기본 `false`: 표적 소실 시 정지. 자동 탐색은 축 방향·설치 범위를 확인한 뒤 별도로 설정 |
| `gimbal_tracker_node` | `detections_topic` | 기본 `/balloon/aiming_target`: 현재 단일 관측의 픽셀 중심. 거리 측정 토픽과 분리 |
| `gimbal_tracker_node` | `require_attitude`, `lock_confirm_frames` | 추적 모드에서 신선한 영상·자세와 연속 3개 후보를 확인한 뒤 추적. 자세/영상 소실 후 재확인 |
| `gimbal_tracker_node` | `max_rate` | 초기 상한 `15.0`, SIYI SDK의 -100..100 명령 단위이며 도/초가 아님 |
| `gimbal_tracker_node` | `attitude_timeout_sec` | 자세 timestamp·수신 경과시간 상한, 기본 `0.5 s`. 검출 스트림은 `lost_timeout_sec` 상한 적용 |
| `mavlink_bridge_node` | `cam_lat_deg`, `cam_lon_deg` | 지상 짐벌 카메라 설치 위치의 위도·경도 `[deg]` (현장 GPS 실측) |
| `mavlink_bridge_node` | `cam_height_above_home_m` | (카메라 회전중심 높이) $-$ (드론 이륙 패드 지면 높이) `[m]` |
| `mavlink_bridge_node` | `require_launch_approval` | 기본 `true`. 유효한 추정 좌표에 대한 송신 승인. FC 무장·비행 준비 확인을 뜻하지 않음 |
| `mavlink_bridge_node` | `approval_timeout_sec` | 기본 `30 s`. 반복 승인으로 연장하지 않으며 취소·만료·좌표 상실·송신 실패 후 재승인 필요 |

### 오프라인 설정 무결성 검사 (장비 연결 전 확인)
```bash
cd /path/to/PX4-ROS2/balloon_sim
./tools/run_hardware_gcs.sh --check
./tools/run_hardware_gcs.sh --mode=track --check
./tools/run_hardware_gcs.sh --mode=locate --check
```
`--check`는 빌드 없이 현재 소스/YAML만 검사하며 카메라·네트워크·짐벌을 열지 않습니다.
기본 미보정 설정에서 preview/track의 구성 검사는 통과해도 locate는 종료 코드 2입니다.
이는 연결 성공이 아니며, 실제 풍선 지름·렌즈 보정·축 방향·영상/자세 지연을 측정해야 합니다.

### 2.1 YOLO와 OpenCV 결합 설정

기본 `opencv`는 추가 학습 모델 없이 작동합니다. 학습 가중치가 준비되면 기존 YAML의
`balloon_detector_node.ros__parameters`에 다음 키를 설정합니다. 다른 카메라·보정 설정은 유지합니다.

```yaml
balloon_detector_node:
  ros__parameters:
    detector_backend: yolo_opencv
    yolo_model_path: /home/xogus/balloon/best.pt
    yolo_class_id: 0       # 현재 로컬 모델 red 클래스. 다른 모델이면 mapping 확인
    yolo_confidence: 0.5
    yolo_imgsz: 640
    yolo_device: cpu
    yolo_color_candidate_rois: true
    yolo_min_color_fraction: 0.1
    max_image_age_sec: 0.5
```

실행기에 전달한 설정 파일 안의 상대 모델 경로는 그 설정 파일의 폴더를 기준으로 해석합니다.
`./tools/run_hardware_gcs.sh --config=/절대/경로/설정.yaml --check`는 모델을 로드하거나
카메라를 열지 않고 공통 설정 검증기로 파일·옵션과 선택 의존성 존재를 검사합니다.
`ultralytics`·`torch` 및 실제 가중치의 호환성과 클래스 의미·추론 성능은 별도 확인해야 합니다.
현재 로컬 모델은 내장카메라 사진 시험과 약55m Gazebo 영상에서 실제 추론했습니다.
이는 실제 A8의50~60m 성능·짐벌 회전·좌표 정확도를 검증한 결과는 아닙니다.
기본 YAML은 `opencv`를 유지하므로 위 YOLO 키를 설정한 뒤 검사합니다.
실행기는 `~/.venvs/balloon/bin/python`이 있으면 사용하고, 없으면 `python3`를 사용합니다.
`BALLOON_PYTHON=/home/xogus/.venvs/balloon/bin/python ./tools/run_hardware_gcs.sh --mode=track --check`
로 검사·UI·ROS 노드의 Python을 명시적으로 통일할 수 있습니다.

USB 실행기의 `yolo_opencv`는 관측 전용이고 `--gimbal-ip` 조합은 시작을 거부합니다.
YOLO 짐벌 추적에는 검출과 제어가 별도 프로세스인 이 Ethernet ROS 경로의 `--mode=track`을 사용합니다.

YOLO는 후보 영역만 정하고 OpenCV는 원본 픽셀의 빨간 윤곽·타원으로 측정합니다.
박스 폭을 실물 지름으로 간주하지 않으며 윤곽 검증에 실패하면 좌표용 검출은 없습니다.
원본 시각을 보존하고 처리 지연이0.5초를 넘으면 추론이 끝난 뒤 결과를 폐기합니다.
모델 실행을0.5초에 강제 중단하는 제한은 아닙니다. 현재 ROS NED 추정은
후보가 여러 개면 `ambiguous_targets`로 필터를 비우므로 다중 풍선의 ID 선택·추적을 완료한 상태는 아닙니다.

거리용 윤곽이 작거나 불완전해도 현재의 완전한 고신뢰 YOLO 후보가 정확히1개라면
`/balloon/aiming_target`으로 조준 중심을 보냅니다. 예측·낮은 신뢰도·잘린 박스는 제외하며,
USB와 같이 박스의 빨강 픽셀 비율도 최소10% 확인합니다(`yolo_min_color_fraction`).
짐벌 추적기는 신선한 실제 자세와 연속3회 관측을 별도로 확인합니다. 영상에 표시하는 칼만
예측 박스를 회전 명령으로 사용하지 않습니다. 원본 영상 좌표로 제어하므로 UI 좌우반전은
짐벌 명령 부호를 바꾸지 않습니다. 실제 축 방향과 제어 이득은 A8 연결 후 확인해야 합니다.
작은 표적을 중앙으로 옮기는 기능이며 자동 줌은 추가하지 않았습니다. A8 디지털 줌의
확대 박스를 새로운 원본 픽셀 정보나 보정된 지름으로 간주하지 않습니다.

---

## 3. 지상 관측 시스템(Ground PC) 실행 방법

### 3.1 Ethernet 영상 확인 → 추적 → 좌표 관측

카메라 전원과 Ethernet을 연결하고 설정의 RTSP 주소·짐벌 IP를 실제 장치에 맞춥니다.
노트북에는 해당 카메라 서브넷으로 직접 연결되는 LAN 주소가 필요합니다. 실행기는
노트북 IP·라우팅·카메라 설정을 자동으로 바꾸지 않습니다. HDMI 캡처 영상은 README의
`run_usb_balloon.sh` 경로를 사용하며, 회전에는 별도 Ethernet 제어 연결이 필요합니다.

```bash
cd /path/to/PX4-ROS2/balloon_sim
./tools/build_workspace.sh
# 기본: RTSP 원본 영상 + 검출. 보정 적용·미터 좌표·짐벌 명령 없음.
./tools/run_hardware_gcs.sh
# 명시적 회전 추적: 신선한 실제 자세와 연속 후보가 있을 때만 명령.
./tools/run_hardware_gcs.sh --mode=track
# 보정된 좌표 관측: 자세는 읽지만 회전 명령을 보내지 않음.
./tools/run_hardware_gcs.sh --mode=locate
```
- 각 명령은 한 번에 하나씩 실행합니다. 열려 있는 USB 카메라 시험창은 Q/Esc로 닫은 뒤 시작합니다. 같은 패키지의 중복 카메라/제어 실행을 잠금으로 차단합니다.
- `--config=/실측/설정.yaml`, `--no-view`를 사용할 수 있습니다. 기본 ROS 도메인189/localhost이며 `BALLOON_HARDWARE_DOMAIN_ID`로 변경합니다. USB187·센서 시뮬188과 구분합니다.
- `track`은 보정이 없어도 픽셀 중심 추적을 할 수 있지만, 유효한 미터 좌표는 보정·시각·불확실도 조건을 모두 충족해야 발행합니다. `locate`는 이 준비 조건이 없으면 시작하지 않습니다. 좌표 품질 기준을 낮춰 미보정 값을 발행하지 않습니다.
- 영상/자세 만료·표적 소실에서는 0 속도를 명령하고, 드라이버는 명령이 0.3초 동안 끊기면 정지를 송신합니다. UDP 송신 성공은 실제 짐벌 정지 확인이 아닙니다.
- RTSP는 최신 프레임 한 장과 재연결 제한시간을 사용합니다. 전처리 후 0.5초를 넘긴 영상은 발행하지 않습니다. 동적 CameraInfo와 검출 시각이 일치해야 좌표를 계산하고, 보정 변경 시 이전 추정치를 비웁니다.
- 자세 응답은 peer/ACK/길이/최근 요청·중복 순번을 검사합니다. 요청 순번과 응답 순번이 같다고 가정하지 않으며, 장치 재부팅·펌웨어별 순번 동작은 실물 확인이 필요합니다. 표시는 호스트 기준 시각이며 센서 촬영 시각이 검증된 것은 아닙니다.
- A8 mini의 SDK 각도 범위는 yaw ±135°, pitch -90~+25°입니다([공식 매뉴얼 v1.6](https://siyi.biz/siyi_file/A8%20mini/A8%20mini%20User%20Manual%20v1.6.pdf)). 시뮬의 연속360° 순찰을 실제 A8에 적용할 수 없습니다. 실물 검색 설정은 pitch 상한20°이며, 검색을 켤 때 위 범위를 벗어나는 설정은 사전 검사에서 거부합니다. 이는 설정 검사이며 추적 중 끝단 정지·설치 축 부호·통신 단절 시 물리 정지를 검증한 것은 아닙니다.
- USB/OpenCV의 선택적 Ethernet 제어도 신선한 실제 자세와 단일 후보의 연속3프레임을 요구하며, 관측·자세 유실 후 다시 확인합니다. USB/YOLO는 여전히 관측 전용입니다. 회전·정지 명령의 기기 수락 ACK와 실제 정지 확인은 아직 연결하지 않았습니다.
- 뷰어 또는 필수 프로세스 종료 시 나머지 프로세스를 정리합니다. 로그는 private 임시 폴더에 두고 종료 시 지웁니다. 강제 종료가 물리 장치의 정지를 보증하지는 않습니다.

| 출력 | 의미 |
|---|---|
| `/balloon/detections` | 원본 윤곽 중심과 평균 타원 지름을 담은 측정 박스, 픽셀 단위. YOLO 후보 박스와 다름 |
| `/balloon/aiming_target` | 현재 단일 관측의 조준 박스. 엄격한 거리 측정이 없어도 가능하며 NED 좌표 입력으로 사용하지 않음 |
| `/balloon/position_ned` | 유효성 기준을 통과한 지상국 기준 NED 위치, 미터 단위 |
| `/balloon/status` | 좌표 후보·불확실도·거부 이유. `valid=false` 후보는 승인된 좌표가 아님 |
| `/gimbal/cmd_rate` | yaw/pitch SDK 속도 명령. 실제 회전 완료 응답이 아님 |

NED는 북·동·아래 방향이며 GPS 위경도와 다릅니다. GPS 변환은 별도 실측 원점과 브리지 설정이 필요합니다.

### 3.2 승인한 좌표 송신 (SiK 모뎀 `/dev/ttyUSB0` 10Hz)
```bash
cd /path/to/PX4-ROS2/balloon_sim
./tools/run_hardware_gcs.sh --mode=locate --with-bridge
```
- 공통 Qt 화면에서 신선하고 유효한 좌표를 확인한 뒤 **좌표 송신 승인**을 누릅니다. **좌표 송신 취소**는 승인을 취소합니다. 만료·편차 초과·거절 뒤에는 취소 확인 후 다시 승인합니다. 브리지 재시작 시 이전 승인은 유지되지 않습니다. USB/센서 시뮬 모드에서는 이 버튼과 기체 비행 명령이 비활성입니다.
- 승인 순간의 NED 목표를 고정합니다. 새 관측이 고정점에서1m 미만이면 송신 목표를 바꾸지 않습니다.1m 이상이면 즉시 송신 보류, 서로 다른 신선한 관측에서0.5초 이상 지속되면 승인을 취소합니다. 보정 revision 변경/좌표 만료도 재승인이 필요합니다. 두 임계값은 `target_drift_tolerance_m`, `target_drift_confirm_sec`이며 실물 측정 정확도를 뜻하지 않습니다.
- 온보드의 기존 `tailsitter_onboard.py` 경로도 동일 글로벌 목표 패킷으로 local NED를 재투영하거나 EMA 갱신하지 않고, 최초 수용한 목표를 유지합니다. 다른 목표는 미시동·지상·제어 시작 전 `WAIT_TARGET`에서만 수용합니다. 비행 중 새 좌표로 경로를 자동 변경하지 않습니다. 이 코드는 가짜 통신으로 검증했으며 실제 기체 제어기/FC 좌표원점 재설정과 비행은 미검증입니다.
- `/balloon/bridge_status`는 승인 상태, 좌표 유효성, 실제 로컬 송신 성공 여부를 구분합니다. 별도 토픽의 좌표·상태가 아직 짝을 이루지 못하면 `waiting_pair`로 그 회차만 송신을 건너뛰고, 실제 데이터 만료 시에는 승인을 취소합니다. UI의 `TRANSMITTING`은 온보드 수신/비행 성공 확인이 아닙니다. FC의 system/component가 일치하는 신선한 HEARTBEAT가 있을 때만 `ARMED`/`DISARMED`를 표시하고, 없으면 `UNKNOWN`입니다. 무장 상태도 비행·정지 완료를 입증하지 않습니다.
- **승인 취소는 후속 좌표 송신을 중단합니다. FC에 비행 중단·착륙 명령을 보내지 않습니다.** 이후 기체 동작은 온보드 제어기와 FC 설정에 달려 있으며 이번에 실기체로 검증하지 않았습니다.
- `tools/approve_launch.sh`와 `/tmp/balloon_launch_approved`는 기존 Gazebo 시뮬레이션 전용입니다. 실기체 뷰어/브리지는 이 파일로 승인하지 않습니다. ROS Bool 승인은 로컬 운용 인터페이스이며 인증 프로토콜이 아닙니다.

---

## 4. 별도 legacy 테일시터 온보드 참고

[`balloon_locator/onboard/`](balloon_locator/onboard/)는 ROS 없이 실행하는 기존 실험 코드입니다.
이 절의 FC 설정과 실행 방법을 기본 MC 기체에 적용하지 않습니다. 현재 지상 카메라 좌표와
실물 MC 비행 제어기 사이의 좌표 정합·통신·임무 통합은 별도 검증 과제입니다.

### 4.1 주요 파일 구성
- [`onboard/detector.py`](balloon_locator/onboard/detector.py): 노즈콘 USB 카메라(`/dev/video0`)에서 적색 풍선을 검출(서브픽셀 타원 피팅)하여 로컬 UDP(`127.0.0.1:15760`)로 `[detected, dx_px, dy_px, radius_px]` 16바이트 패킷을 고속 송신합니다.
- [`onboard/tailsitter_onboard.py`](balloon_locator/onboard/tailsitter_onboard.py): 기존 온보드 제어 구현입니다. 이번 관측·설정 검사에서는 비행 동작을 검증하지 않았습니다.
- [`onboard/run_tailsitter.sh`](balloon_locator/onboard/run_tailsitter.sh): 기존 프로세스 기동·종료 래퍼입니다. 프로세스가 종료됐다는 사실은 비행체의 안전정지 완료를 뜻하지 않습니다.

### 4.2 PX4 Flight Controller (FC) 쿼드 테일시터 설정 (QGroundControl)

현재 기본 [`stl_pacer_quad.json`](balloon_locator/config/stl_pacer_quad.json)은 **멀티콥터(MC)** 설정입니다.
아래 표는 이전 **쿼드 테일시터** 실험의 참고값이며 기본 MC 설정과 다릅니다.
실물 FC에 동일 설정을 적용하라는 지시가 아닙니다.
- **전체 상세 파라미터 표**: **[`PX4_PARAMETERS.md`](PX4_PARAMETERS.md)**
- **QGC 일괄 불러오기 파일**: **[`px4_quadtailsitter.params`](balloon_locator/config/px4_quadtailsitter.params)**

| 구분 | PX4 파라미터 | 설정값 | 설명 |
| :--- | :--- | :--- | :--- |
| **기체 프레임** | `SYS_AUTOSTART` | 실기체 미확정 / `1045` (legacy SITL) | 실물 FC/펌웨어·로터 배치 확인 필요. 기존13003은 로컬v1.17에서 확인되지 않음 |
| **제어 할당** | `CA_AIRFRAME` | `4` | Tailsitter VTOL 제어 할당 모드 |
| **로터/서보 수** | `CA_ROTOR_COUNT` / `CA_SV_CS_COUNT` | `4` / `0` | 조종면(엘리베이터/에일러론 서보) 없이 4개 모터 차동 추력으로만 피치·롤·요 제어 |
| **로터 추력축** | `CA_ROTOR0..3_AX, AY, AZ` | `0.0, 0.0, -1.0` | 4개 로터 모두 기체 코 방향($-\mathbf{z}_b$)으로 추력 발생 |
| **로터 위치 (FRD)** | `CA_ROTOR0..3_PX, PY, PZ` | `stl_pacer_quad` 규격 | Rotor 0: `(0, +0.12, 0.015)` CCW (`KM=+0.01`)<br>Rotor 1: `(0, -0.12, 0.015)` CCW (`KM=+0.01`)<br>Rotor 2: `(+0.12, 0, 0.015)` CW (`KM=-0.01`)<br>Rotor 3: `(-0.12, 0, 0.015)` CW (`KM=-0.01`) |
| **FC 장착 방향** | `SENS_BOARD_ROT` | 보드 장착 방향에 맞춤 | **기체를 지면에 수직으로 세워 놓았을 때(코가 하늘)** QGC 인공수평계가 `Roll = 0°, Pitch = 0°`가 되도록 수평(Level Horizon) 보정 필수 |
| **대기속도계 해제** | `SYS_HAS_NUM_ASPD` / `FW_USE_AIRSPD` | `0` / `0` | 피토관(Airspeed Sensor) 미장착 기체에서 센서 에러 방지 |
| **호버 추력** | `MPC_THR_HOVER` | `0.28 ~ 0.68` (기체 중량비) | 2kg 6S P2207 기준 약 `0.28~0.35`, 실기체 호버링 테스트값 반영 |
| **MAVLink 포워딩** | `MAV_0_FORWARD` / `MAV_1_FORWARD` | `1` / `1` | SiK 모뎀(TELEM1)으로 들어온 지상국 `COMMAND_INT`를 온보드 컴퓨터(TELEM2/USB)로 전달 |

### 4.3 온보드 제어기 실행 명령

#### Step 1: 오프라인 파라미터 검증 (하드웨어 I/O 없음)
```bash
cd /path/to/PX4-ROS2/balloon_sim/balloon_locator/onboard
./run_tailsitter.sh
```

#### Step 2: 기존 온보드 실행 예시 (종말 영상 조향 비활성)
아래는 기존 소스에 포함된 실행 예시이며 자동 무장 요청을 포함합니다. `WAIT_TARGET` 등은 코드의 상태명일 뿐 실제 기체 상태의 증거가 아닙니다. 이륙·귀환·착륙의 실제 수행 및 완료는 이번 점검에서 확인되지 않았으며, 아래 예시를 실기체에 적용하지 마세요.
```bash
./run_tailsitter.sh --execute \
  --url /dev/ttyACM0 --baud 921600 \
  --takeoff-alt 20.0 \
  --fx 640.0 --fy 640.0 \
  --balloon-diameter 0.30 \
  --cruise-speed 14.0 \
  --hover-thrust 0.68
```
> **비상 제어권 전환 미검증:** 기존 코드는 모드 변경을 감지하도록 작성돼 있지만, 실제 FC·RC·통신 상실 상황에서의 수락 여부와 동작은 확인하지 않았습니다. 즉시 제어권 반환이나 안전정지를 보장하는 문구로 사용하지 마세요.
