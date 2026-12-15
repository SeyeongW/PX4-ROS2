"""2.0 kg / 4S 무타면 쿼드 테일시터 물리 파라미터 정의 (params.py).

기존 리포지토리의 실측·설계 근거를 그대로 계승합니다:
- 질량 및 관성모멘트: ground/balloon_locator/config/stl_pacer_quad.json (m = 2.0 kg, J = diag(0.02, 0.02, 0.01))
- 로터 기하 및 회전방향: 쿼드_테일시터_설계제작_및_비행제어_보고서.md 표 2 (CA_AIRFRAME=4, L = 0.120 m, k_m = 0.010 m)
- 4S 추진 한계: 10주차_보고서_2026-12-03.md (4S 기준 MPC_THR_HOVER = 0.62 -> 총 최대추력 31.63 N, TWR = 1.613)
- 모터 비대칭 응답 시상수: stl_pacer_quad.json (가속 tau_up = 0.025 s, 감속 tau_down = 0.050 s)
- 노즈 고정 카메라: Raspberry Pi Camera Module 2 (-Z_b 광축 정렬, HFOV = 62.2°, VFOV = 48.8°, 지연 27 ms)
"""
from dataclasses import dataclass, field
import math
import numpy as np


@dataclass(frozen=True)
class TailsitterParams:
    """2.0 kg 4S 무타면 로켓형 쿼드 테일시터 물리 파라미터."""

    # ── 1. 환경 및 중력 상수 ─────────────────────────────────────────────
    g: float = 9.80665                 # 중력가속도 [m/s^2] (NED +Z 방향)
    rho_air: float = 1.225             # 해수면 표준 공기밀도 [kg/m^3]

    # ── 2. 기체 질량 및 관성 (2.0 kg 기준) ────────────────────────────────
    mass_kg: float = 2.0               # 배터리 포함 총질량 [kg]
    J_xx: float = 0.020                # Roll(배-등 축) 관성모멘트 [kg·m^2]
    J_yy: float = 0.020                # Pitch(좌-우 축) 관성모멘트 [kg·m^2]
    J_zz: float = 0.010                # Yaw(노즈 추력축 스핀) 관성모멘트 [kg·m^2]

    # ── 3. 4S 배터리 추진계 및 로터 배치 (Body FRD, CA_AIRFRAME = 4) ──────
    battery_cells: int = 4             # 4S LiPo (공칭 14.8V, 만충 16.8V)
    hover_throttle: float = 0.62       # 4S 수직 호버링 정규화 스로틀 (MPC_THR_HOVER = 0.62)
    min_throttle: float = 0.05         # 공중 아이들 최소 스로틀 비율 (스핀 스톨 방지)
    arm_length_m: float = 0.120        # 중심축으로부터 4개 모터까지의 팔 길이 L [m]
    yaw_moment_coeff_m: float = 0.010  # 반토크 비례계수 k_m = Q / T [m]
    tau_motor_up_s: float = 0.025      # 모터 가속(추력 증가) 1차 지연 시상수 [s]
    tau_motor_down_s: float = 0.050    # 모터 감속(추력 감소) 1차 지연 시상수 [s]

    # 고속 전진 시 프로펠러 유입류(Inflow) 추력 감쇠 및 로터 디스크 횡항력
    # (KV1850 x 4S 14.8V 부하 회전수 ~388 rev/s x 피치 ~0.095 m -> 이론 피치 한계 유속 36.8 m/s)
    prop_pitch_speed_mps: float = 36.8 # 4S 프로펠러 피치 한계 유속 V_pitch [m/s]
    inflow_decay_gain: float = 0.85    # 전진비(J) 증가에 따른 유효 추력 감쇠율
    rotor_h_drag_coeff: float = 0.008  # 횡류 발생 시 프로펠러 디스크 H-Force 계수 [s/m]

    # ── 4. 원통 동체(Ø80mm x 409mm) + 4모터 포드 + 십자 테일핀(저종횡비 AR≈1.2) 공력 ──
    body_area_m2: float = 0.0160       # 원통 동체 + 4개 모터 암/포드 전면 유효 투영면적 [m^2]
    planform_area_m2: float = 0.0280   # 세장 원통 + 저종횡비 십자 테일핀 유효 수직항력 면적 [m^2]
    cd_axial: float = 0.62             # 노즈 정면(받음각 0°) 동체·모터포드 축방향 유해항력 계수
    cn_alpha: float = 1.80             # 저종횡비(Jones 이론 pi/2*AR) 선형 수직항력 기울기 [1/rad]
    cd_perp: float = 1.35              # 대받음각(90° 측면 평판) 크로스플로우 항력계수
    cp_offset_z_m: float = 0.045       # 무게중심(CG) 대비 압력중심(CP) 꼬리(+Z_b) 오프셋 [m] (정안정 여유 4.5 cm)
    aero_damp_xy: float = 0.018        # 피치/롤 공력 회전 감쇠 계수 [m^2]
    aero_damp_z: float = 0.004         # 추력축 스핀 공력 회전 감쇠 계수 [m^2]

    # ── 5. 노즈 고정 단안 카메라 (-Z_b 추력축 정렬) ───────────────────────
    cam_hfov_deg: float = 62.2         # 수평 화각 [deg] (Pi Camera Module 2)
    cam_vfov_deg: float = 48.8         # 수직 화각 [deg]
    cam_width_px: int = 640            # 영상 가로 해상도 [px]
    cam_height_px: int = 480           # 영상 세로 해상도 [px]
    vision_delay_s: float = 0.027      # 노출 + 검출 파이프라인 총 지연 (약 27 ms)

    @property
    def weight_N(self) -> float:
        """기체 중량 m*g [N]."""
        return self.mass_kg * self.g

    @property
    def hover_thrust_per_motor_N(self) -> float:
        """수직 호버링 시 모터 1개당 필요 추력 [N]."""
        return 0.25 * self.weight_N

    @property
    def max_total_thrust_N(self) -> float:
        """4S 배터리 최대 총 추력 [N] (T_max_tot = m*g / hover_throttle)."""
        return self.weight_N / self.hover_throttle

    @property
    def max_motor_thrust_N(self) -> float:
        """4S 배터리 모터 1개당 최대 정적 추력 [N]."""
        return 0.25 * self.max_total_thrust_N

    @property
    def min_motor_thrust_N(self) -> float:
        """공중 아이들 시 모터 1개당 최소 추력 [N]."""
        return self.min_throttle * self.max_motor_thrust_N

    @property
    def twr(self) -> float:
        """추력대중량비 (Thrust-to-Weight Ratio = 1 / hover_throttle)."""
        return self.max_total_thrust_N / self.weight_N

    @property
    def inertia_matrix(self) -> np.ndarray:
        """3x3 기체 관성행렬 J [kg·m^2]."""
        return np.diag([self.J_xx, self.J_yy, self.J_zz])

    @property
    def inertia_inv(self) -> np.ndarray:
        """3x3 기체 관성행렬 역행렬 J^{-1}."""
        return np.diag([1.0 / self.J_xx, 1.0 / self.J_yy, 1.0 / self.J_zz])

    @property
    def allocation_matrix(self) -> np.ndarray:
        """4로터 추력 [T0, T1, T2, T3]^T -> [T_tot, tau_x, tau_y, tau_z]^T 변환 행렬 G.

        보고서 표 2 로터 배치 (Body FRD, 추력축 = -Z_b):
          - Rotor 0: +Y_b (우측, CCW) -> Roll -L, Yaw +k_m
          - Rotor 1: -Y_b (좌측, CCW) -> Roll +L, Yaw +k_m
          - Rotor 2: +X_b (배면, CW)  -> Pitch +L, Yaw -k_m
          - Rotor 3: -X_b (등쪽, CW)  -> Pitch -L, Yaw -k_m
        """
        L = self.arm_length_m
        km = self.yaw_moment_coeff_m
        return np.array([
            [1.0,  1.0,  1.0,  1.0],
            [ -L,   +L,  0.0,  0.0],
            [0.0,  0.0,   +L,   -L],
            [+km,  +km,  -km,  -km],
        ], dtype=float)

    @property
    def allocation_inv(self) -> np.ndarray:
        """[T_tot, tau_x, tau_y, tau_z]^T -> [T0, T1, T2, T3]^T 역변환 행렬 G^{-1}."""
        L = self.arm_length_m
        km = self.yaw_moment_coeff_m
        return np.array([
            [0.25, -0.5 / L,  0.0,     +0.25 / km],
            [0.25, +0.5 / L,  0.0,     +0.25 / km],
            [0.25,  0.0,     +0.5 / L, -0.25 / km],
            [0.25,  0.0,     -0.5 / L, -0.25 / km],
        ], dtype=float)

    @property
    def cam_fx(self) -> float:
        return self.cam_width_px / (2.0 * math.tan(math.radians(self.cam_hfov_deg) * 0.5))

    @property
    def cam_fy(self) -> float:
        return self.cam_height_px / (2.0 * math.tan(math.radians(self.cam_vfov_deg) * 0.5))
