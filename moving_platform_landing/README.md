# 이동 플랫폼 추격·경로계획 및 ArUco/MPC 정밀착륙 (`moving_platform_landing`)

도심·산악 장애물 환경에서의 3차원 경로계획(`A*` → `SFC` → `B-spline` → `QP-MPC`)과 이동 중인 지상 플랫폼(트레일러/로버) 상판 ArUco 마커에 대한 상대좌표계 MPC 정밀착륙을 다루는 ROS 2 / PX4 프로젝트 워크스페이스입니다.

## 폴더 구조

| 디렉터리 / 파일 | 역할 |
| :--- | :--- |
| [`camera/`](camera/) | `aruco_landing`(마커 검출·자세 추정), `gimbal_camera`, `siyi_gimbal` 패키지 |
| [`flight/`](flight/) | `path_plan`(전역·지역 경로계획 및 추종 MPC), `mpc_landing`(실기체 착륙), `offboard`, `trailer_link` |
| [`simulation/`](simulation/) | `gazebo`(도심/산악/트랙 월드 및 실행 스크립트), `landing_mpc`(SITL 상대좌표 착륙 MPC), `gz_bridge`, `px4_models` |
| [`gcs/`](gcs/) | 도심 장애물 맵 및 경로 시각화 지상 관제 패키지 (`drone_gcs`) |
| [`config/`](config/) | Jetson ↔ PC 분산 통신을 위한 CycloneDDS / FastDDS 설정 |
| [`terrain/`](terrain/) | 산악 지형 고도 데이터 |
| [`docs/`](docs/) | [실기체·하드웨어 검증 기록](docs/hardware_validation.md), [로버-드론 협동 설계안](docs/rover_drone_cooperation_plan.md), [트랙 추종 보고서](docs/track_following_2026-06-07.md) |
| [`정밀착륙_진행보고서.md`](정밀착륙_진행보고서.md) | ArUco 마커 정밀착륙 시스템 구축 보고서 |

## 빌드 및 시뮬레이션 실행

본 폴더(`moving_platform_landing/`)를 기준으로 `colcon build` 및 시뮬레이션 런처를 실행합니다.

```bash
cd moving_platform_landing
colcon build --symlink-install
source install/setup.bash

# PX4 SITL 커스텀 모델 심링크 설정 및 실행 예시
./simulation/gazebo/setup_px4_sitl.sh
./simulation/gazebo/run_px4_map.sh city        # 또는 mountain
./simulation/gazebo/run_gimbal.sh mission      # 이동 트레일러 짐벌 MPC 정밀착륙
```

세부 알고리즘 및 진행 이력은 [`flight/path_plan/PROGRESS.md`](flight/path_plan/PROGRESS.md) 및 [`simulation/landing_mpc/README.md`](simulation/landing_mpc/README.md)를 참고하세요.
