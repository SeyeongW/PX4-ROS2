# balloon_locator 실물 준비·운용

ROS2 Humble 센서 지상국 패키지다. 전체 실행 모드와 진입점은 [루트 실행 안내](../README.md),
실물 연결과 설정은 [하드웨어 안내](../HARDWARE_GUIDE.md)를 기준으로 한다.
실물 경로는 카메라 → 검출·윤곽 측정 → 보정된 카메라·자세를 이용한 위치 추정이다.
공통 UI는 유효 좌표의 송신 승인·취소를 지원하며 bridge는 승인 좌표를 고정한다.
짐벌 회전은 `track` 모드로 선택한다. **실물 MC의 3m 이륙·Bézier 비행 제어는 연결·검증되지 않았다.**

## 빌드와 의존성

공통 UI는 이 저장소의 `support/jol_perception`을 사용하므로 `balloon_locator/`만 복사하지 않는다.
`ground` 소스와 `support/`, `tools/`를 함께 준비하고, 깨끗한 ROS Humble 터미널에서
이 workspace의 설치본을 빌드한다. 외부 `ros2_nub`/`ros2_jol` 설치본은 필요하지 않다.

```bash
source /opt/ros/humble/setup.bash
# ground 루트에서 실행
./tools/build_workspace.sh
source install/local_setup.bash
```

시스템 의존성 준비는 [설치 안내](../docs/run.md#1-환경)를 따른다. 빌드 실행기는 시스템 패키지를
자동 설치하지 않는다. `jol_perception`은 실물 공통 UI에도 필요하며 Gazebo만의 선택 의존성이 아니다.
`ros2 run balloon_locator hardware_ui --help`로 설치된 관측 UI 옵션을 확인할 수 있다.
일반 실행은 종료 처리·중복 실행 잠금이 있는 루트의 `tools/run_*.sh`를 사용한다.

## 장비 없이 관제 화면과 표시 필터 확인

기종 불일치와 GPS 누락, 재연결 표시는 [`balloon-sim replay`](../README.md#관제-상태-모의-재생)로 확인한다.
합성한 수신 메시지를 메모리에서 해석하고 화면 표시를 검사한다. ROS나 실물 장비는 필요하지 않다.

빌드를 마친 뒤 `ground`에서 실행한다. 아래 명령은 카메라나 직렬 포트를 열지 않으며 비행 명령을 보내지 않는다.

```bash
source /opt/ros/humble/setup.bash
source install/local_setup.bash
python3 -m balloon_locator.display_response
QT_QPA_PLATFORM=offscreen ROS_LOCALHOST_ONLY=1 python3 -m pytest -q \
  balloon_locator/test/test_display_response.py \
  balloon_locator/test/test_camera_display.py \
  balloon_locator/test/test_hardware_ui.py \
  -k 'display_model or receive_to_paint or ros_pump or preview_reuses or field_fps'
```

시뮬·USB·이더넷 관제에서 주 영상에 마우스를 올리면 최근 2초 동안 처음 그린 프레임 수와 수신 후 지연의 중앙값·95백분위가 나온다.
같은 프레임을 다시 그린 경우는 집계하지 않는다. 수신 시각을 확인할 수 없는 과거 영상은 지연 계산에서 제외한다.
측정 구간은 관제 노드의 ROS 수신부터 Qt 그리기 이벤트 시작까지다. 카메라 노출, 디코딩, 네트워크 전송과 모니터 출력 시간은 포함하지 않는다.

### 표시 필터의 안정성 해석

`display_response`는 위치·속도 숫자 표시용 칼만 필터를 1·2·5·10·20·30 Hz로 비교한다.
입력은 측정값이고 출력은 해당 표본의 보정 직후 값이다. 일정 주기, 전송 지연 없음, 정상상태 이득, 변화율 제한이 작동하지 않는 경우를 가정한다.
화면 보간과 반올림, 실제 통신, FC 및 짐벌의 동역학은 포함하지 않는다.

표본율은 비교용 가정값이다. 일반 RF 상태 관측기의 보고 간격은 약 0.5초이며 관제 상태창은 최소 0.2초 간격으로 갱신한다.
실제 필터는 새 원본 표본의 시각 차이를 사용한다. 같은 메시지의 재보고와 화면 갱신은 새 표본이 아니다.
1·2 Hz에서는 1 Hz 사인파 응답을 생략한다. 영상 FPS로 숫자 필터의 표본율을 정하지 않는다.

여유 목표는 위상여유 30~60°와 이득여유 6 dB 이상으로 정하고 반올림 전에 비교한다.
고정 표본율 5~30 Hz를 1 Hz 간격으로 검사했을 때 두 표시 필터가 모두 목표를 충족했다.
5 Hz에서 위치 표시는 40.15°와 7.37 dB, 속도 표시는 36.72°와 6.22 dB였다.
1·2 Hz에서는 두 필터 모두 극점이 단위원 안에 있지만 여유 목표에는 미달한다.
이 결과만으로 실제 RF 수신 주기나 비행제어기의 안정성을 판단할 수 없다.
60° 초과는 지정 범위를 벗어난 것으로 표시한다. 이 판정만으로 불안정하다고 볼 수 없다.

| 출력 항목 | 의미 |
| --- | --- |
| 위상여유 | 필터 내부의 예측 오차 피드백이 단위 이득을 지나는 주파수에서 측정한다. |
| 이득여유 | 나이퀴스트 주파수에서 극점 하나가 −1에 도달하는 양의 이득 배수를 dB로 환산한다. 직류의 개루프 중복 극점은 위상교차에서 제외한다. |
| 대역폭 | 측정값에서 표시값까지의 응답이 직류 이득보다 처음 3.000 dB 낮아지는 주파수다. 표본율의 절반까지 교차하지 않으면 `None`을 반환한다. |
| BIBO | 선형 모델의 모든 폐루프 극점 크기가 1 미만이면 유계 입력에 대한 출력도 유계다. |

주기 Δt, 정상상태 이득 p = K₀와 d = Δt·K₁을 사용한다. 내부 개루프와 표시 전달함수는 각각
`L(z) = ((p+d)z−p)/(z−1)²`, `H(z) = (L(z)+p)/(1+L(z))`이다.
이득여유와 위상여유는 L에서, 대역폭과 극점은 H에서 구한다. 관제 앱의 필터 이득을 바꾸지 않는다.

상태창은 위치·속도·홈 거리·고도·지상 속력의 예측 구간이나 표시값이 원본과 다를 때 `EST`를 붙인다. 예측 종료 후에는 마지막 원본 보고값을 회색으로 유지하고
툴팁에서 마지막 보고를 확인할 수 있다. GPS의 위치 유효성은 위성 수·HDOP·수신기 고정 상태와 구분한다.
USB 진단의 색상 ROI 개수는 처리 결과다. 0개는 해당 보고에서 처리한 영역이 없음을 뜻하며 미보고는 미확인으로 표시한다.

중첩 시험은 같은 초기 상태와 시각에서 두 계단 입력에 대해 `|y(a+b)−y(a)−y(b)|`를 구한다.
변화율 제한이 개입하면 중첩은 깨질 수 있다. 중첩은 선형성 검사이고 BIBO 안정성은 별도로 판정한다.
주기 변동·표본 누락·3.5초 중단은 유한 시계열을 별도 재생해 검사한다. 실기체 안정성과 비행 가능 여부는 미확인이다.

### 비교한 공개 구현

- [ROS 2 image_view](https://github.com/ros-perception/image_pipeline/blob/humble/image_view/src/image_view_node.cpp)와
  [rqt_image_view](https://github.com/ros-visualization/rqt_image_view/blob/rolling-devel/src/rqt_image_view/image_view.cpp)의 최신 영상 보관 방식을 참고했다.
  관제에서는 한 번의 ROS 처리에서 받은 마지막 영상만 표시하고, 같은 프레임의 화면 크기가 유지되면 크기 변환을 생략한다.
- [QGroundControl 영상 수신부](https://github.com/mavlink/qgroundcontrol/blob/master/src/VideoManager/VideoReceiver/GStreamer/GstVideoReceiver.cc)는
  수신과 영상 출력 단계의 시간을 구분한다. 관제에서는 각 프레임의 수신 시각과 처음 그린 시각을 연결하고, 보조 뷰어에서는 ROS 시간이 멈춰도 단조 시계로 만료를 판별한다.
- 필터 모델은 [python-control 0.10.2의 dlqe](https://python-control.readthedocs.io/en/0.10.2/generated/control.dlqe.html)와
  [margin](https://python-control.readthedocs.io/en/0.10.2/generated/control.margin.html) 계산 및 실제 필터에 합성 사인파를 넣은 결과로 대조했다. 일반 실행에 python-control 설치는 필요 없다.

## 장비 연결 전 설정 검사

USB 영상과 별도 USB-UART 짐벌 제어를 함께 쓰는 현재 책상 시험은 다음으로 연다.
아래 경로는 실제 확인한 CP2102 짐벌 포트이며 기체 텔레메트리 포트와 다르다.

```bash
./tools/run_usb_balloon_yolo.sh --input-fps 30 --viewer dashboard \
  --gimbal-serial /dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0 \
  --gimbal-patrol --max-rate 23
```

UI 순찰은 아래 pitch −10°에서 yaw ±120°를 훑은 뒤, 끝에서 좌우 회전을
멈추고 위 +15°로 올려 반대 방향을 훑는다. 두 행을 번갈아 반복하며 각도는
현재 확인한 책상 장착 기준이다. `--gimbal-patrol`을 빼면 UI에서 순찰을 시작할 수 있다.
풍선 확인→중앙 조준→3배,
사용자의 **좌표 락**→5.5배 관측으로 전환한다. 줌 응답과 새 프레임을 확인하고
ROI를 다시 만들며, 정지·락 해제를 UI에서 요청할 수 있다. 3배는 계속 추적하는
단계다. 5.5배와 새 표적 관측이 확인되기 전에 유실되면 미완료 락 요청만
취소하고 다시 추적한다. 확대 직후에는 2초 재획득 시간을 준다. 확정된 5.5배 락에서
영상은 정상인데 표적만 2초 이상 사라지면 락을 취소하고 3배로 줄인다. 같은 방향의
넓어진 시야에서 재탐색하며, 새 관측 3회 확인 후 3배 추적을 재개한다. 자동으로
5.5배 락이나 경로 준비를 복원하지 않으며 사용자가 다시 요청해야 한다.
영상 자체가 끊기거나 멈춘 경우는 정지를 유지하고 락 해제/순찰을 다시 요청한다.
USB 기본 속도 상한은
SDK 23(기존15의 약1.5배 명령 크기)이며 도/초나 정확한 각속도 배율은 아니다.
Ethernet 기본15는 유지한다. 순찰 끝단·행 목표 근처는 감속하며, 5.5배 양축은
중앙의 작은 오차를 유지 구간으로 받아들이고 지속 오차 확인 후 미세 보정한다.
화면 전체 폭/높이의 4% 안에서는 정지하고, 6% 밖의 같은 방향 오차가 새 영상
3개 이상·0.15초 지속돼야 보정한다. 12% 이내는 SDK6의 50ms 펄스와 최소300ms
대기를 사용하고, 더 큰 오차는 SDK6 이내에서 따라간다. 영상 유실 시에는 정지한다.
실물 시험에서 내부 녹화 모드
1080p의 5.5배 요청은 실제5.2배에 멈췄고, 내부720p에서는5.5배까지 확인됐다.
이 장치 설정을 실행기가 자동 변경하지는 않는다.

현재 MacroSilicon 변환기에서 1080p로 수신하려면 위 명령에
`--width 1920 --height 1080 --input-fps 30`을 추가한다. 2026-12-03에는
V4L2 실제 협상값 1920×1080 MJPEG와 약30FPS 수신을 확인했다. 기본값은
720p이며, USB 수신 해상도 확인만으로 카메라 HDMI 원본의 세부 해상도까지
검증된 것은 아니다. 내부 녹화 모드·YOLO 추론 크기는 이 인자로 바뀌지 않는다.

관측 락은 세계좌표 교정 완료를 뜻하지 않는다. `--calibration-file`의 실측 줌을
`--calibration-zoom`으로 지정해야 하며 배율이 다르면 거리 좌표를 차단한다.
`--mission-context`에는 실측 `world_frame`/`home_world`/`ned_reference`와 GPS 등의
`command_context`와 명시적인 `plan_options`를 제공한다(필드 정의: `usb_mission.py`).
`plan_options`는 controller_profile, max_speed, max_acceleration, max_jerk, takeoff_height,
standoff, target_is_virtual_waypoint, target_is_pass_through_gate를 모두 지정해야 한다.
시뮬의 수치가 실기체 검증값을 대신하지 않는다. 이 설정을 쓸 때 USB 앱은
원래 수신시각을 유지한 `/gimbal/attitude`·`/gimbal/zoom`도 발행한다. 별도로 교정한
기존 locator의 `/balloon/status`에서 현재 줌의 실제 허용 프레임과 일치하는 NED·공분산을
받아야 경로 준비가 가능하다. 설정 파일의 임의 대상 좌표로 이를 대체하지 않는다.
기체 시작점은 사용자 지정 근삿값 `[3,0,-1]m`이며 실제 FC 위치가 아니다.
현재 현장 교정이 없어 **실물 경로 준비는 입력 대기**다. `--field-profile`은 USB 앱과
기존 UKF에 같은 교정·지름·축 설정을 적용한다. 유효한 관측이면 로컬 경로를 계산하며
UI의 **Pi 경로 준비**로 전체 곡선 수신과 임시 보관을 확인할 수 있다. 실제 비행은 하지 않는다.
`balloon-station --check --field-profile /절대경로/field_station.json`은 프로필 로드만 검사한다.
프로필 교정 배율은 좌표 락과 같은5.5배여야 한다. 검사 성공은 장비 연결·교정 실측 검증이 아니다.

UI의 **드론 출발**은 실제 Pi/FC 실행기 미연결로 비활성이다. 상속한 시뮬 비행 서비스를
USB 모드에서 호출하지 않는다. 실측 경로 초안이 만료되면 그림은 검토용으로 유지하지만
실행 준비 상태로 표시하지 않는다.

UI의 **상세 → 통신 시험 → 시험 경로 준비 → 모의 출발**은 별도 시험이다.
`station_rehearsal.py`가 기존 SSH/CH340 연결을 재사용해 Pi 모의 위치를 받고,
현재 `stl_pacer_quad.json`의 계획 옵션으로 기존 `build_static_plan`을 실행한다.
전체 계획은 XY/거리·고도 그림으로 표시하고, 별도 32점 표본을 MAVLink2 TUNNEL로 전송한다.
Pi가 경로 개수·해시를 확인하면 최대 30초 동안 수동 출발을 기다린다. 같은 해시의
UI 출발 요청을 받았을 때만 모의 START를 보내고, 요청한 5개 위치와 모의 정지 ACK를
돌려준다. 출발/정지는 메모리 상태 전환이며 FC 실행기를 호출하지 않는다. `synthetic_test`/
`world_z_up_test` 데이터는 실측 mission에 넣지 않는다. 현재 MC 시뮬 설정은
8m/s 상한·3m 연속 상승·표적 통과 후 5m 정지다. 실제 기체 추종이나 Gazebo 물리 실행을 뜻하지 않는다.
응답 유실 시 최대 3회 전송하고 순번·세션·중복·유한 좌표를 검사한다. 시험 종료/취소 시
로컬 포트와 임시 SSH 응답기를 정리하며 Pi에도 4초 무요청·전체 60초 종료 제한이 있다.
수동 대기 중에는 1초마다 해시를 확인하는 모의 keepalive를 보낸다. UI는 `--wait-for-start`를
사용하며, 옵션 없는 CLI는 기존 자동 왕복 진단용이다.

```bash
ros2 run balloon_locator hardware_check --config balloon_locator/config/balloon_locator.yaml
ros2 run balloon_locator hardware_check --config balloon_locator/config/balloon_locator.yaml --bridge
```

검사는 카메라·시리얼·네트워크·ROS 노드를 열지 않는다. `configuration_valid`는 설정 구조,
`sensor_estimation_configured`는 보정/불확실도 준비 조건을 뜻한다. 장비 연결과 실제 교정,
비행 적합성은 인증하지 않는다. 기본 파일은 미보정이므로 종료코드2가 정상적인 결과다.
Ethernet 카메라는 보정이나 줌 일치가 확인되지 않아도 `/camera/preview`로 원본을 제공한다.
공통 UI는 보정 영상이 없으면 이 미리보기를 표시하고 좌표 송신 승인을 막는다.
보정된 `/camera/image_raw`와 CameraInfo는 기존 검증을 통과한 프레임만 제공한다.
`--range-m 40`은 광학 예산을 위한 카메라→목표 거리 가정이다. 수평40m·상향 표적의
실제 사선거리보다 짧은 낙관적 하한이며 좌표 제어 입력이 아니다.

| 설정 | 실측·확인 내용 |
|---|---|
| `calibration_file` | 표준 ROS camera_calibration YAML의 K/D/R/P·영상크기. 실제 파일을 지정하며 예제행렬은 제공하지 않음 |
| `calibration_zoom` | 그 보정을 촬영한 고정 줌. 최근 `/gimbal/zoom`이 일치해야 보정 영상 발행 |
| `image_width/height` | locator·tracker·보정파일·실제 영상의 크기가 일치해야 함 |
| `latency_sec`, `attitude_latency_sec` | 영상 decode 완료/자세 수신과 실제 측정 시각의 차이. 기본0은 측정값이 아님 |
| `balloon_diameter_m`와 오차 | 실제 지름, 타원·변형·픽셀 지름 편향 포함. 공통 오차는 평균으로 줄지 않음 |
| `base_heading_deg`, 각 축 sign/zero | 북 기준 설치 방위와 SIYI 축 부호·영점. yaw_sign=+1은 기존 미측정값 |
| `calibration_valid` | 위 설치·광학·시각 검증 완료 후에만 true. 기본false 유지 |
| `cam_lat/lon`, `cam_height_above_home_m` | 카메라 회전중심의 실측 GPS, 드론 홈 지면 대비 높이. 기본NaN |

카메라는 단일 카메라·항등 R·plumb_bob/rational_polynomial을 지원한다. 왜곡보정한 영상과
유효 K·D=0의 CameraInfo를 동일 시각/프레임으로 발행한다. 출력 토픽 이름은 기존
`/camera/image_raw`를 유지하므로 보정파일 사용 시 이미 보정된 영상임을 주의한다.
줌 변경에 대한 다중 교정표는 지원하지 않는다. RTSP stamp는 **decode 완료−실측 latency의
추정값**이며 센서 노출시각을 직접 읽은 값이 아니다. FFmpeg 내부 버퍼 지연도 실측해야 한다.

기본1920px·81°·30cm·40m는 명목 약8.4px 표적이며 현재 설정은 좌표 허용σ0.5m를 만족하지 못한다.
정확한 준비 상태와 광학 오차 예산은 위 오프라인 검사로 확인한다. 게이트를 느슨하게 바꾸지 말고 줌별 교정과 크기/픽셀
편향을 측정해야 한다. `require_camera_info=true`로 명목 FOV 좌표 생성을 차단한다.

## 센서 지상국 실행

측정 설정을 준비하고 실제 센서 연결을 의도할 때 다음 명령을 사용한다.
이번 코드 검사에서는 이 실물 실행을 하지 않았다.

```bash
./tools/run_hardware_gcs.sh --mode=locate --config=/절대/경로/balloon_locator.yaml
```

모드에 필요한 센서 노드와 관측 UI를 실행한다. 설정오류는 노드 생성 전에 거부하고,
필수 노드나 UI 종료 시 지상국 전체를 종료한다. 미보정 상태의 영상 확인은 기본 `preview`를
사용한다. `locate`는 보정 준비가 안 됐으면 시작하지 않는다. `--no-view`로 UI만 생략할 수 있다.
기본 실물 tracker는 **시야 안에서 검출한 표적의 중심 정렬**을 하며 표적 소실 시 정지를 요청한다.
자동 탐색은 기본 꺼져 있고 설치 범위·축 방향을 확인한 뒤 별도로 설정해야 한다.
카메라 연결·보정·지연 설정과 짐벌 IP·포트·poll 주기·watchdog·자세 지연은 시작 시에만
적용한다. 실행 중 `ros2 param set`은 거부하므로 YAML을 수정한 뒤 지상국을 재시작한다.

USB/ROS는 같은 검출 파이프라인을 사용한다. 선택형 `yolo_opencv`의 로컬 가중치·클래스 설정은
[YOLO 연결 안내](../README.md#학습한-yolo-모델-연결)를 따른다. YOLO 후보 박스만으로 거리를 계산하지 않는다.
광학좌표와 NED 좌표는 공통 구체 투영 역산을 사용하며, 실제 풍선 형상·지름·보정 오차는 별도 측정 대상이다.
현재 NED 추정은 여러 후보가 동시에 들어오면 `ambiguous_targets`로 기존 필터를 초기화한다.
이는 잘못된 목표 혼합을 막는 처리이며 지속적인 다중 표적 ID 선택 기능을 대신하지 않는다.

`/balloon/position_ned`와 `/balloon/estimate`는 보정·표본수·불확실도·원본시각 조건을 통과한
좌표만 발행한다. `/balloon/status`에는 준비 여부와 거부 이유를 발행한다. 표적을 옮기거나
실험 조건을 바꾸면 `/balloon/reset`을 호출한다.

좌표는 NED(+북,+동,+아래)다. SIYI 회전은 312 순서 `Rz(yaw)Rx(roll)Ry(pitch)`다.
ArduPilot은 raw yaw를 반전하므로 설치 축 검증 없이 현재 부호를 실측값으로 사용하지 않는다.
카메라 NED와 PX4 EKF local NED의 원점/기준방향은 같다고 가정하지 않는다.

## 기체 탑재 스크립트 경계

드론 탑재 스크립트는 리포 루트의 `drone/` 폴더로 분리했다. 실행에 필요한 `common.py`, `guidance.py`,
검출 코드가 있으므로 파일 하나만 따로 복사하지 않는다. ROS 없이 사용하지만 numpy/OpenCV/
pymavlink 등 import하는 의존성은 필요하다.

- `offboard_follower.py`: 공중에서 수신 위경도/홈 상대고도 목표를 따르는 별도 방식.
- `interceptor.py`와 `run.sh`: 원본 PN/자동ARM·5m 이륙 실험. **UI의3m/Bézier 방식이 아니다.**
- `detector.py`의 UDP 소비자는 `interceptor.py`다. ROS detector와의 중복은 standalone 실행
  목적이 있으므로 미사용 파일로 삭제하지 않았다.

기본 실행은 인자검사 후 종료하며 장치/socket/로그를 열지 않는다. `--execute`를 명시하면
기존 실물 제어 경로가 활성화되고 interceptor는 유효 목표 수신 후 자동ARM할 수 있다.
이 옵션은 비행 준비 인증이 아니다. 자동실행 서비스로 등록하지 않는다.

```bash
python3 ../../drone/offboard_follower.py --help
../../drone/run.sh  # 오프라인 인자검사만
```

FCU heartbeat 제한시간·주소/품질 검사·새 telemetry·setpoint 선행 스트림을 적용했다.
ACK 수락과 실제 상태 전환은 따로 확인한다. ACK는3초, ARM/모드는5초, 이륙 상태는30초
내에 확인하지 못하면 종료하며 같은 요청을 무한 재전송하지 않는다. interceptor는 유효한
FCU HOME_POSITION을 받기 전에는 ARM/이륙하지 않는다. 이륙 명령의 고도는
`HOME 해발고도 + 상대 상승고도`로 전송하고, 실제 상승 확인에는 홈 상대고도를 사용한다.
HOME에 유효한 시각이 있으면 중복·후퇴를 거부한다. 제어 시작 뒤 HOME 위경도/고도가
바뀌면 종료하므로, FCU가 ARM 시 HOME을 갱신하는 경우도 원점을 확인하고 재준비해야 한다.
기존16바이트 비전 UDP/COMMAND_INT에는 원본 노출시각·순번이 없으므로 네트워크
재전송을 완전히 검증하지 못한다. MAVLink1 HOME에는 확장 timestamp가 없을 수 있다.
watchdog 종료는 FCU 비무장·착륙 성공을 보장하지 않으며 failsafe/조종권 인계를 확인해야 한다.
새로운 실물 프로토콜/비행 미션 통합은 별도 검증이 필요하다.
명시한 `--log`만 보존하며 기본 legacy launcher 출력은 개인 임시 폴더에서 종료 후 제거한다.

## 검증과 출처

합성 영상·가짜 캡처/FCU로 오류·종료·좌표 계약을 검증한다. 실제 SIYI 연결, 모뎀,
GPS/시각 정합, 물성 식별과 실물 비행은 미검증이다. 최신 시험·Gazebo·미달 항목은
옵시디언의 `04 카메라 풍선 위치추정 - PX4 ROS2` 노트에서 확인한다.

- [ROS 카메라 YAML 형식](https://github.com/ros-perception/image_common/blob/humble/camera_calibration_parsers/src/parse_yml.cpp)
- [OpenCV 4.5.4 FFmpeg timeout](https://github.com/opencv/opencv/blob/4.5.4/modules/videoio/include/opencv2/videoio.hpp)
- [ROS Image 행 stride와 CameraInfo](https://github.com/ros2/common_interfaces/tree/humble/sensor_msgs/msg)
- [ArduPilot SIYI 312 구현](https://github.com/ArduPilot/ardupilot/blob/master/libraries/AP_Mount/AP_Mount_Siyi.cpp)
- [PX4 v1.17 Offboard](https://docs.px4.io/v1.17/en/flight_modes/offboard)
- [MAVLink HOME_POSITION 고도 단위](https://mavlink.io/en/messages/common.html#HOME_POSITION)
- [PX4 v1.17 이륙 해발고도 처리](https://github.com/PX4/PX4-Autopilot/blob/v1.17.0/src/modules/navigator/navigator_main.cpp)
