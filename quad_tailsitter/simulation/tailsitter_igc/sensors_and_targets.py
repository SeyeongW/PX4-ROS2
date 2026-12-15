"""노즈 고정 단안 카메라 관측·화각(FOV) 모델 및 회피 표적 동역학 (sensors_and_targets.py).

1) NoseCameraSensor:
   - drone/tailsitter_onboard.py 의 pixel_to_los_ned() 좌표 규약과 100% 일치:
     * 광축 전방 = -Z_b
     * 영상 우측 (+dx_px) = +Y_b
     * 영상 상단 (+dy_px) = -X_b
   - 27 ms 비전 파이프라인 지연 버퍼 및 사각 센서 화각(62.2° x 48.8°) 이탈 여부 판정 포함.

2) EvasiveTarget:
   - 요격 제어기를 시험하기 위한 3가지 회피기동 표적(급선회 Break-Turn, 급감속 Hard-Brake, 3D 나선 Barrel-Roll).
"""
from collections import deque
from dataclasses import dataclass
import math
import numpy as np

from .params import TailsitterParams


@dataclass
class CameraObservation:
    """노즈 카메라 관측 결과 패킷."""
    in_fov: bool               # 표적이 카메라 사각 화각(HFOV x VFOV) 내부에 존재하는지 여부
    in_front: bool             # 표적이 기수 전방 반구(r_z < 0)에 있는지 여부
    off_boresight_deg: float   # 기수 광축(-Z_b)과 표적 시선(LOS) 사이의 편각 [deg]
    dx_px: float               # 영상 중심 대비 수평 픽셀 오차 (+우측) [px]
    dy_px: float               # 영상 중심 대비 수직 픽셀 오차 (+상단) [px]
    diam_px: float             # 표적 투영 직경 [px]
    range_m: float             # 실제 이격 거리 [m]
    rel_frd: np.ndarray        # 기체 좌표계(FRD) 기준 표적 상대 위치 [r_x, r_y, r_z] [m]


class NoseCameraSensor:
    """추력축(-Z_b) 고정 단안 비전 센서 모델 (노출·추론 지연 버퍼 지원)."""

    def __init__(self, params: TailsitterParams = TailsitterParams(), target_diameter_m: float = 0.30):
        self.p = params
        self.target_diameter_m = target_diameter_m
        self._tan_half_h = math.tan(math.radians(params.cam_hfov_deg) * 0.5)
        self._tan_half_v = math.tan(math.radians(params.cam_vfov_deg) * 0.5)
        self._history = deque()

    def reset(self):
        self._history.clear()

    def project_instantaneous(self, drone_pos_ned: np.ndarray, R_ned_frd: np.ndarray,
                              target_pos_ned: np.ndarray) -> CameraObservation:
        """지연 없는 현재 시각의 기하학적 투영 및 화각(FOV) 내부 판정."""
        rel_ned = target_pos_ned - drone_pos_ned
        dist = float(np.linalg.norm(rel_ned))
        if dist < 1e-6:
            return CameraObservation(True, True, 0.0, 0.0, 0.0, 640.0, 0.0, np.zeros(3))

        rel_frd = R_ned_frd.T @ rel_ned
        rx, ry, rz = float(rel_frd[0]), float(rel_frd[1]), float(rel_frd[2])
        forward_depth = -rz  # -Z_b 가 전방이므로 forward_depth > 0 이어야 카메라 앞쪽
        in_front = forward_depth > 0.05

        # 기수(-Z_b)와 시선 벡터 사이의 총 각도 (Off-boresight angle)
        cos_ang = float(np.clip(forward_depth / dist, -1.0, 1.0))
        off_boresight_deg = math.degrees(math.acos(cos_ang))

        if not in_front:
            return CameraObservation(False, False, off_boresight_deg, 0.0, 0.0, 0.0, dist, rel_frd)

        tan_h = ry / forward_depth
        tan_v = (-rx) / forward_depth
        in_fov = (abs(tan_h) <= self._tan_half_h) and (abs(tan_v) <= self._tan_half_v)

        dx_px = self.p.cam_fx * tan_h
        dy_px = self.p.cam_fy * tan_v
        diam_px = self.p.cam_fx * self.target_diameter_m / max(forward_depth, 0.1)
        return CameraObservation(
            in_fov=in_fov,
            in_front=True,
            off_boresight_deg=off_boresight_deg,
            dx_px=dx_px,
            dy_px=dy_px,
            diam_px=diam_px,
            range_m=dist,
            rel_frd=rel_frd,
        )

    def observe(self, t: float, drone_pos_ned: np.ndarray, R_ned_frd: np.ndarray,
                target_pos_ned: np.ndarray, use_delay: bool = True) -> CameraObservation:
        """27 ms 비전 파이프라인 지연을 반영한 카메라 관측치 반환."""
        obs_now = self.project_instantaneous(drone_pos_ned, R_ned_frd, target_pos_ned)
        self._history.append((t, obs_now))
        if not use_delay or self.p.vision_delay_s <= 0.0:
            return obs_now

        t_query = t - self.p.vision_delay_s
        delayed_obs = self._history[0][1]
        while len(self._history) > 1 and self._history[1][0] <= t_query:
            self._history.popleft()
            delayed_obs = self._history[0][1]
        return delayed_obs


@dataclass
class TargetState:
    pos_ned: np.ndarray
    vel_ned: np.ndarray
    acc_ned: np.ndarray


class EvasiveTarget:
    """회피기동 표적 시나리오 생성기 (Local NED).

    mode:
      - 'break_turn' : 직선 비행하다가 trigger_time 이후 측면+상방 급선회 가속
      - 'hard_brake' : 빠르게 도주하다가 trigger_time 이후 급브레이크(감속) + 횡이탈
      - 'barrel_roll': 3차원 코르크스크류 나선 회피 기동
    """

    def __init__(
        self,
        mode: str = 'break_turn',
        init_pos_ned=(65.0, 0.0, -25.0),
        init_vel_ned=(8.0, 0.0, 0.0),
        trigger_time_s: float = 2.2,
        max_lat_acc_mps2: float = 14.0,
        brake_acc_mps2: float = -12.0,
    ):
        if mode not in ('break_turn', 'hard_brake', 'barrel_roll', 'const_vel'):
            raise ValueError(f'Unknown target maneuver mode: {mode}')
        self.mode = mode
        self.init_pos = np.array(init_pos_ned, dtype=float)
        self.init_vel = np.array(init_vel_ned, dtype=float)
        self.trigger_time_s = trigger_time_s
        self.max_lat_acc = max_lat_acc_mps2
        self.brake_acc = brake_acc_mps2
        self.state = TargetState(self.init_pos.copy(), self.init_vel.copy(), np.zeros(3))

    def reset(self) -> TargetState:
        self.state = TargetState(self.init_pos.copy(), self.init_vel.copy(), np.zeros(3))
        return self.state

    def compute_accel(self, t: float, vel: np.ndarray) -> np.ndarray:
        if self.mode == 'const_vel':
            return np.zeros(3, dtype=float)

        if self.mode == 'break_turn':
            if t < self.trigger_time_s:
                return np.zeros(3, dtype=float)
            # 현재 속도 벡터에 수직한 방향(동쪽 + 상승)으로 급격한 선회 가속도 인가
            spd = float(np.linalg.norm(vel))
            fwd = vel / spd if spd > 0.5 else np.array([1.0, 0.0, 0.0])
            up_ref = np.array([0.0, 0.0, -1.0])
            side = np.cross(up_ref, fwd)
            s_norm = float(np.linalg.norm(side))
            side = side / s_norm if s_norm > 1e-3 else np.array([0.0, 1.0, 0.0])
            return self.max_lat_acc * (0.88 * side + 0.47 * up_ref)

        if self.mode == 'hard_brake':
            if t < self.trigger_time_s:
                return np.zeros(3, dtype=float)
            dt_ev = t - self.trigger_time_s
            spd = float(np.linalg.norm(vel))
            # 속도가 2.0 m/s 이하로 줄어들 때까지 강한 역브레이크 + 옆으로 Jink 회피
            a_brake = (self.brake_acc * (vel / spd)) if (spd > 2.0 and dt_ev < 1.4) else np.zeros(3)
            a_jink = np.array([0.0, 0.75 * self.max_lat_acc, -0.35 * self.max_lat_acc])
            return a_brake + a_jink

        # 'barrel_roll': 연속 3차원 나선 회피
        omega = 2.4
        return np.array([
            0.0,
            self.max_lat_acc * math.cos(omega * t),
            -0.75 * self.max_lat_acc * math.sin(omega * t),
        ], dtype=float)

    def step(self, t: float, dt: float) -> TargetState:
        p0, v0 = self.state.pos_ned, self.state.vel_ned
        a1 = self.compute_accel(t, v0)
        v2 = v0 + 0.5 * dt * a1
        a2 = self.compute_accel(t + 0.5 * dt, v2)
        v3 = v0 + 0.5 * dt * a2
        a3 = self.compute_accel(t + 0.5 * dt, v3)
        v4 = v0 + dt * a3
        a4 = self.compute_accel(t + dt, v4)

        self.state.pos_ned = p0 + (dt / 6.0) * (v0 + 2.0 * v2 + 2.0 * v3 + v4)
        self.state.vel_ned = v0 + (dt / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
        # 지면 충돌 방지 (최소 고도 3m 유지)
        if self.state.pos_ned[2] > -3.0:
            self.state.pos_ned[2] = -3.0
            self.state.vel_ned[2] = min(0.0, self.state.vel_ned[2])
        self.state.acc_ned = self.compute_accel(t + dt, self.state.vel_ned)
        return self.state
