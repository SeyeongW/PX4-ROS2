"""6-DOF 무타면 쿼드 테일시터 물리 동역학 엔진 (dynamics.py).

기존 점질량 테스트와 달리 실제 비행에서 제어기를 괴롭히는 핵심 물리 요소를 모두 포함합니다:
  1) SO(3) 회전행렬 기구학 (로드리게스 행렬 지수함수 적분 -> 90° 수평/수직 천이 시 짐벌락 0%)
  2) 4개 모터 개별 포화 [T_min, T_max] 및 비대칭 추력 지연 (가속 25ms / 감속 50ms)
  3) 고속 전진 시 프로펠러 축방향 유입류(Inflow) 추력 감쇠 및 횡류 H-Force 항력
  4) 원통 동체 + 십자 테일핀의 0°~180° 전 받음각 3차원 비선형 공력 및 꼬리 풍향계 복원 토크
  5) INDI 제어기 검증을 위한 자이로 각속도·각가속도 센서 측정 모델 (저역통과필터 및 노이즈 지원)
"""
from dataclasses import dataclass
import math
import numpy as np

from .params import TailsitterParams


def skew(v: np.ndarray) -> np.ndarray:
    """3차원 벡터 v -> 외적 반대칭 행렬 [v]_x."""
    return np.array([
        [0.0,   -v[2],  v[1]],
        [v[2],   0.0,  -v[0]],
        [-v[1],  v[0],  0.0],
    ], dtype=float)


def so3_exp(omega_dt: np.ndarray) -> np.ndarray:
    """로드리게스 공식(Rodrigues' formula)을 이용한 정확한 SO(3) 회전 업데이트 exp([omega*dt]_x)."""
    theta = float(np.linalg.norm(omega_dt))
    if theta < 1e-10:
        return np.eye(3) + skew(omega_dt)
    axis = omega_dt / theta
    K = skew(axis)
    return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """회전행렬 R (Body FRD -> Local NED) -> 단위 쿼터니언 [w, x, y, z] (Shepperd 알고리즘)."""
    tr = float(np.trace(R))
    if tr > 0.0:
        S = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * S, (R[2, 1] - R[1, 2]) / S, (R[0, 2] - R[2, 0]) / S, (R[1, 0] - R[0, 1]) / S])
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = np.array([(R[2, 1] - R[1, 2]) / S, 0.25 * S, (R[0, 1] + R[1, 0]) / S, (R[0, 2] + R[2, 0]) / S])
    elif R[1, 1] > R[2, 2]:
        S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = np.array([(R[0, 2] - R[2, 0]) / S, (R[0, 1] + R[1, 0]) / S, 0.25 * S, (R[1, 2] + R[2, 1]) / S])
    else:
        S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = np.array([(R[1, 0] - R[0, 1]) / S, (R[0, 2] + R[2, 0]) / S, (R[1, 2] + R[2, 1]) / S, 0.25 * S])
    return q / np.linalg.norm(q)


@dataclass
class TailsitterState:
    """쿼드 테일시터의 17차원 전체 물리 상태."""
    pos_ned: np.ndarray        # [N, E, D] 관성 위치 [m] (고도 = -D)
    vel_ned: np.ndarray        # [vN, vE, vD] 관성 속도 [m/s]
    R_ned_frd: np.ndarray      # 3x3 자세 회전행렬 (Body FRD -> Local NED, 기수 방향 = -R[:, 2])
    omega_frd: np.ndarray      # [p, q, r] 기체 각속도 [rad/s]
    motor_thrusts: np.ndarray  # [T0, T1, T2, T3] 4개 모터의 현재 실제 정적 추력 [N]

    def copy(self) -> 'TailsitterState':
        return TailsitterState(
            pos_ned=self.pos_ned.copy(),
            vel_ned=self.vel_ned.copy(),
            R_ned_frd=self.R_ned_frd.copy(),
            omega_frd=self.omega_frd.copy(),
            motor_thrusts=self.motor_thrusts.copy(),
        )

    @property
    def nose_ned(self) -> np.ndarray:
        """NED 좌표계에서 현재 기수(-Z_b)가 가리키는 단위벡터."""
        return -self.R_ned_frd[:, 2]

    @property
    def altitude_m(self) -> float:
        """지면 기준 상대 고도 [m] (-pos_ned[2])."""
        return float(-self.pos_ned[2])

    @property
    def speed_mps(self) -> float:
        """3차원 비행 속력 [m/s]."""
        return float(np.linalg.norm(self.vel_ned))

    @property
    def tilt_from_vertical_deg(self) -> float:
        """수직 기립(코가 하늘 [0,0,-1]) 대비 현재 기수가 숙여진 각도 [deg] (수평 순항 시 90°)."""
        cos_tilt = float(np.clip(-self.nose_ned[2], -1.0, 1.0))
        return math.degrees(math.acos(cos_tilt))


class QuadTailsitterPlant:
    """2.0 kg / 4S 무타면 쿼드 테일시터 6-DOF 물리 시뮬레이션 플랜트."""

    def __init__(self, params: TailsitterParams = TailsitterParams(), gyro_lpf_cutoff_hz: float = 45.0):
        self.p = params
        self.gyro_lpf_cutoff_hz = gyro_lpf_cutoff_hz
        self.state = self.make_hover_state()
        self.true_omega_dot = np.zeros(3, dtype=float)
        self.meas_omega_filt = np.zeros(3, dtype=float)
        self.meas_omega_dot_filt = np.zeros(3, dtype=float)
        self.last_aero_force_frd = np.zeros(3, dtype=float)
        self.last_aero_torque_frd = np.zeros(3, dtype=float)
        self.last_prop_force_frd = np.zeros(3, dtype=float)
        self.last_prop_torque_frd = np.zeros(3, dtype=float)

    def make_hover_state(self, pos_ned=(0.0, 0.0, -20.0), vel_ned=(0.0, 0.0, 0.0),
                         R_ned_frd=None) -> TailsitterState:
        """지정 위치·자세에서 호버링 추력으로 초기화된 상태 생성."""
        R0 = np.eye(3, dtype=float) if R_ned_frd is None else np.array(R_ned_frd, dtype=float)
        T0 = np.full(4, self.p.hover_thrust_per_motor_N, dtype=float)
        return TailsitterState(
            pos_ned=np.array(pos_ned, dtype=float),
            vel_ned=np.array(vel_ned, dtype=float),
            R_ned_frd=R0,
            omega_frd=np.zeros(3, dtype=float),
            motor_thrusts=T0,
        )

    def reset(self, state: TailsitterState = None) -> TailsitterState:
        self.state = self.make_hover_state() if state is None else state.copy()
        self.true_omega_dot[:] = 0.0
        self.meas_omega_filt[:] = self.state.omega_frd
        self.meas_omega_dot_filt[:] = 0.0
        return self.state

    def compute_aerodynamics_frd(self, v_air_frd: np.ndarray, omega_frd: np.ndarray):
        """0°~180° 전 받음각에서 특이점이 없는 원통 동체 + 십자 테일핀 3D 공력 힘·토크 계산.

        v_air_frd = [u_b, v_b, w_b]^T:
          - 기수가 앞으로(-Z_b 방향) 날아갈 때 w_b < 0 (전진 축속도 V_axial = -w_b)
          - 옆바람/받음각이 생기면 횡류 V_perp = sqrt(u_b^2 + v_b^2) > 0
        """
        u_b, v_b, w_b = float(v_air_frd[0]), float(v_air_frd[1]), float(v_air_frd[2])
        v_perp = math.hypot(u_b, v_b)
        v_total = math.sqrt(u_b * u_b + v_b * v_b + w_b * w_b)

        # 1) 수직항력(양력 + 대받음각 평판 항력): C_N(alpha) = C_N_alpha*sin(a)*cos(a) + C_D_perp*sin^2(a)
        q_perp_factor = 0.5 * self.p.rho_air * self.p.planform_area_m2 * (
            self.p.cn_alpha * abs(w_b) + self.p.cd_perp * v_perp
        )
        f_ax = -q_perp_factor * u_b
        f_ay = -q_perp_factor * v_b

        # 2) 축방향 유해 항력 (원통 전면 투영 면적 기준)
        f_az = -0.5 * self.p.rho_air * self.p.body_area_m2 * self.p.cd_axial * v_total * w_b
        f_aero = np.array([f_ax, f_ay, f_az], dtype=float)

        # 3) 압력중심(꼬리 방향 +Z_b 오프셋) 풍향계 토크 r_cp x F_aero + 각속도 공력 댐핑
        r_cp = np.array([0.0, 0.0, self.p.cp_offset_z_m], dtype=float)
        damp_vec = np.array([
            self.p.aero_damp_xy * omega_frd[0],
            self.p.aero_damp_xy * omega_frd[1],
            self.p.aero_damp_z * omega_frd[2],
        ], dtype=float)
        tau_aero = np.cross(r_cp, f_aero) - 0.5 * self.p.rho_air * v_total * damp_vec
        return f_aero, tau_aero

    def compute_propulsion_frd(self, motor_thrusts: np.ndarray, v_air_frd: np.ndarray):
        """고속 유입류 추력 감쇠와 횡류 로터 H-항력이 반영된 4로터 추진력 및 토크 계산."""
        u_b, v_b, w_b = float(v_air_frd[0]), float(v_air_frd[1]), float(v_air_frd[2])
        v_axial_forward = max(0.0, -w_b)

        # 전진 속도가 프로펠러 피치 속도에 가까워질수록 실제 유효 추력 감소
        inflow_scale = max(0.15, 1.0 - self.p.inflow_decay_gain * (v_axial_forward / self.p.prop_pitch_speed_mps))
        t_eff = motor_thrusts * inflow_scale

        wrench = self.p.allocation_matrix @ t_eff
        t_tot = float(wrench[0])
        tau_prop = wrench[1:4]

        # 프로펠러 디스크 횡방향 H-Force 항력 + 추력축(-Z_b) 총 추력
        f_hx = -self.p.rotor_h_drag_coeff * t_tot * u_b
        f_hy = -self.p.rotor_h_drag_coeff * t_tot * v_b
        f_prop = np.array([f_hx, f_hy, -t_tot], dtype=float)
        return f_prop, tau_prop, t_eff

    def _derivatives(self, s: TailsitterState, cmd_thrusts_clamped: np.ndarray, wind_ned: np.ndarray):
        """RK4 적분을 위한 상태 미분치 (dp, dv, omega, domega, dT) 계산."""
        v_rel_ned = s.vel_ned - wind_ned
        v_air_frd = s.R_ned_frd.T @ v_rel_ned

        f_prop, tau_prop, _ = self.compute_propulsion_frd(s.motor_thrusts, v_air_frd)
        f_aero, tau_aero = self.compute_aerodynamics_frd(v_air_frd, s.omega_frd)

        # 병진 가속도 (Local NED)
        g_vec = np.array([0.0, 0.0, self.p.g], dtype=float)
        acc_ned = g_vec + (s.R_ned_frd @ (f_prop + f_aero)) / self.p.mass_kg

        # 회전 각가속도 (Body FRD): J * domega = -omega x (J*omega) + tau_prop + tau_aero
        J_omega = self.p.inertia_matrix @ s.omega_frd
        domega = self.p.inertia_inv @ (-np.cross(s.omega_frd, J_omega) + tau_prop + tau_aero)

        # 비대칭 모터 1차 지연 (가속 시 tau_up = 25ms, 감속 시 tau_down = 50ms)
        taus = np.where(cmd_thrusts_clamped >= s.motor_thrusts, self.p.tau_motor_up_s, self.p.tau_motor_down_s)
        dT = (cmd_thrusts_clamped - s.motor_thrusts) / taus

        return s.vel_ned, acc_ned, s.omega_frd, domega, dT, f_prop, tau_prop, f_aero, tau_aero

    def step(self, motor_thrust_cmd_N: np.ndarray, dt: float,
             wind_ned: np.ndarray = None, gyro_noise_std: float = 0.0) -> TailsitterState:
        """4개 모터 추력 명령 [T0, T1, T2, T3] (단위: N)으로 물리 상태를 dt초만큼 RK4 적분."""
        if wind_ned is None:
            wind_ned = np.zeros(3, dtype=float)
        u_cmd = np.clip(np.asarray(motor_thrust_cmd_N, dtype=float),
                        self.p.min_motor_thrust_N, self.p.max_motor_thrust_N)

        s0 = self.state
        dp1, dv1, w1, dw1, dT1, fp, tp, fa, ta = self._derivatives(s0, u_cmd, wind_ned)

        s2 = TailsitterState(
            pos_ned=s0.pos_ned + 0.5 * dt * dp1,
            vel_ned=s0.vel_ned + 0.5 * dt * dv1,
            R_ned_frd=s0.R_ned_frd @ so3_exp(0.5 * dt * w1),
            omega_frd=s0.omega_frd + 0.5 * dt * dw1,
            motor_thrusts=s0.motor_thrusts + 0.5 * dt * dT1,
        )
        dp2, dv2, w2, dw2, dT2, *_ = self._derivatives(s2, u_cmd, wind_ned)

        s3 = TailsitterState(
            pos_ned=s0.pos_ned + 0.5 * dt * dp2,
            vel_ned=s0.vel_ned + 0.5 * dt * dv2,
            R_ned_frd=s0.R_ned_frd @ so3_exp(0.5 * dt * w2),
            omega_frd=s0.omega_frd + 0.5 * dt * dw2,
            motor_thrusts=s0.motor_thrusts + 0.5 * dt * dT2,
        )
        dp3, dv3, w3, dw3, dT3, *_ = self._derivatives(s3, u_cmd, wind_ned)

        s4 = TailsitterState(
            pos_ned=s0.pos_ned + dt * dp3,
            vel_ned=s0.vel_ned + dt * dv3,
            R_ned_frd=s0.R_ned_frd @ so3_exp(dt * w3),
            omega_frd=s0.omega_frd + dt * dw3,
            motor_thrusts=s0.motor_thrusts + dt * dT3,
        )
        dp4, dv4, w4, dw4, dT4, *_ = self._derivatives(s4, u_cmd, wind_ned)

        omega_mid = (w1 + 2.0 * w2 + 2.0 * w3 + w4) / 6.0
        self.state = TailsitterState(
            pos_ned=s0.pos_ned + (dt / 6.0) * (dp1 + 2.0 * dp2 + 2.0 * dp3 + dp4),
            vel_ned=s0.vel_ned + (dt / 6.0) * (dv1 + 2.0 * dv2 + 2.0 * dv3 + dv4),
            R_ned_frd=s0.R_ned_frd @ so3_exp(dt * omega_mid),
            omega_frd=s0.omega_frd + (dt / 6.0) * (dw1 + 2.0 * dw2 + 2.0 * dw3 + dw4),
            motor_thrusts=np.clip(
                s0.motor_thrusts + (dt / 6.0) * (dT1 + 2.0 * dT2 + 2.0 * dT3 + dT4),
                self.p.min_motor_thrust_N, self.p.max_motor_thrust_N,
            ),
        )

        # 직교성 미세 수치 오차 보정 (SVD 없이 고속 그람-슈미트 정규직교화)
        R = self.state.R_ned_frd
        x_b = R[:, 0] / np.linalg.norm(R[:, 0])
        y_b = R[:, 1] - np.dot(R[:, 1], x_b) * x_b
        y_b /= np.linalg.norm(y_b)
        z_b = np.cross(x_b, y_b)
        self.state.R_ned_frd = np.column_stack((x_b, y_b, z_b))

        # 센서 및 디버그 물리량 기록 (PX4 vehicle_angular_velocity LPF 모사)
        self.true_omega_dot = dw1
        self.last_prop_force_frd, self.last_prop_torque_frd = fp, tp
        self.last_aero_force_frd, self.last_aero_torque_frd = fa, ta

        raw_gyro = self.state.omega_frd.copy()
        if gyro_noise_std > 0.0:
            raw_gyro = raw_gyro + np.random.normal(0.0, gyro_noise_std, size=3)
        alpha_lpf = (2.0 * math.pi * self.gyro_lpf_cutoff_hz * dt) / (
            1.0 + 2.0 * math.pi * self.gyro_lpf_cutoff_hz * dt
        )
        prev_omega_filt = self.meas_omega_filt.copy()
        self.meas_omega_filt = (1.0 - alpha_lpf) * self.meas_omega_filt + alpha_lpf * raw_gyro
        omega_dot_est = (self.meas_omega_filt - prev_omega_filt) / max(dt, 1e-6)
        self.meas_omega_dot_filt = (1.0 - alpha_lpf) * self.meas_omega_dot_filt + alpha_lpf * omega_dot_est

        return self.state
