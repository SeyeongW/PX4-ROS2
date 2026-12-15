# PX4-ROS2 자율비행 프로젝트 저장소

본 저장소는 PX4 Autopilot 및 ROS 2 기반의 자율비행 연구 과제를 **프로젝트 단위 독립 워크스페이스**로 구분하여 관리합니다.

---

## 프로젝트 구성

```text
PX4-ROS2/
├── moving_platform_landing/    # [프로젝트 1] 이동 플랫폼 추격·경로계획 및 ArUco/MPC 정밀착륙
│   ├── camera/                 # 하방/짐벌 카메라, ArUco 검출 및 SIYI 짐벌 드라이버
│   ├── flight/                 # A* → SFC → B-spline → QP-MPC 경로계획 및 실기체 착륙 제어
│   ├── simulation/             # Gazebo 월드(도심/산악/트랙), PX4 커스텀 기체, 상대좌표 착륙 MPC
│   ├── gcs/                    # 도심 경로계획 및 임무 관제 GUI (drone_gcs)
│   ├── config/                 # Jetson ↔ PC DDS 통신 설정
│   └── docs/                   # 실기체 검증 기록, 로버-드론 협동 설계안, 작업 로그
│
└── quad_tailsitter/            # [프로젝트 2] 무타면 쿼드 테일시터 표적 추적 및 고기동 추종 제어
    ├── ground/                 # 지상 SIYI 짐벌 광학 추적 스테이션, 6-DOF UKF 추정 및 시뮬레이션
    ├── drone/                  # 온보드(Raspberry Pi) MAVLink 프리플라이트 승인 및 100 Hz 비행제어
    ├── simulation/             # 2.0 kg / 4S 6-DOF 강체·공력 수학적 모델링 및 제어공학 해석/시뮬레이션
    │   └── tailsitter_igc/     # SO(3) 동역학, Routh/근궤적/보드선도/지연보상 해석 및 추종 제어 설계
    ├── figures/                # 시스템 모델링 및 제어기 주파수·시간영역 성능 검증 선도
    └── reports/                # 설계·제작 보고서, 주차별 진행 보고서 및 연구노트
```

---

## 프로젝트별 바로가기

1. **[이동 플랫폼 경로계획 및 정밀착륙 (`moving_platform_landing/`)](moving_platform_landing/README.md)**
   - 도심·산악 3차원 전역/지역 경로계획 (`A*` → `SFC` → `B-spline` → `TrackingMPC`)
   - 주행 중인 트레일러/로버 상판 ArUco 마커 인식 및 상대좌표계 MPC 정밀착륙 (`landing_mpc`, `mpc_landing`)

2. **[무타면 쿼드 테일시터 표적 추적 및 고기동 비행제어 (`quad_tailsitter/`)](quad_tailsitter/README.md)**
   - 지상 팬·틸트 광학 스테이션(`ground/`) + 기체 탑재 100 Hz $\text{SO}(3)$ 비행제어(`drone/`)
   - 2.0 kg / 4S 무타면 쿼드 테일시터 6-DOF 동역학·전 영역 공력 수학적 모델링 및 고전·현대 제어기 설계(`simulation/tailsitter_igc/`)
