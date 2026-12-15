"""2.0 kg / 4S 무타면 쿼드 테일시터 시스템 모델링 물리 검증 및 비행 영역 해석 (verify_system_model.py)."""
import math
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simulation.tailsitter_igc.params import TailsitterParams
from simulation.tailsitter_igc.dynamics import QuadTailsitterPlant, so3_exp
from simulation.tailsitter_igc.sensors_and_targets import NoseCameraSensor


def run_verification():
    p = TailsitterParams(mass_kg=2.0, battery_cells=4, hover_throttle=0.62)
    plant = QuadTailsitterPlant(p)
    dt = 0.001  # 1000 Hz 물리 적분

    # ── 검증 1: 4S 호버링 평형 및 SO(3) 직교성 보존 확인 ────────────────────
    plant.reset()
    hover_cmd = np.full(4, p.hover_thrust_per_motor_N)
    for _ in range(1000):
        s = plant.step(hover_cmd, dt)
    alt_drift = abs(s.altitude_m - 20.0)
    ortho_err = float(np.linalg.norm(s.R_ned_frd.T @ s.R_ned_frd - np.eye(3)))
    assert alt_drift < 1e-10, f'Hover drift too large: {alt_drift}'
    assert ortho_err < 1e-12, f'SO(3) orthogonality lost: {ortho_err}'

    # ── 검증 2: 모터 비대칭 스텝 응답 (가속 25ms vs 감속 50ms) ─────────────
    plant.reset()
    t_hist, thr_norm_hist = [], []
    for k in range(300):
        t_cur = k * dt
        cmd_t = p.max_motor_thrust_N if t_cur < 0.12 else p.min_motor_thrust_N
        s = plant.step(np.full(4, cmd_t), dt)
        t_hist.append(t_cur * 1000.0)
        thr_norm_hist.append(float(np.mean(s.motor_thrusts)) / p.max_motor_thrust_N)

    # ── 검증 3: 단일 축(Wings-Level 피치 2모터) vs 대각선 축(4모터 동시) 조향 토크 ──
    # 호버 추력 상태에서 얻을 수 있는 최대 순간 각가속도 비교
    d_avail = min(p.max_motor_thrust_N - p.hover_thrust_per_motor_N,
                  p.hover_thrust_per_motor_N - p.min_motor_thrust_N)
    # (a) 기존 Wings-Level 순수 피치: Rotor 2, 3 두 개만 차동
    cmd_pitch_only = np.array([
        p.hover_thrust_per_motor_N,
        p.hover_thrust_per_motor_N,
        p.hover_thrust_per_motor_N - d_avail,
        p.hover_thrust_per_motor_N + d_avail,
    ])
    # (b) Roll 고정 해제 45° 대각선 조향: Rotor 0,1,2,3 네 개 모두 차동
    cmd_diag_4motor = np.array([
        p.hover_thrust_per_motor_N + d_avail,
        p.hover_thrust_per_motor_N - d_avail,
        p.hover_thrust_per_motor_N - d_avail,
        p.hover_thrust_per_motor_N + d_avail,
    ])
    tau_single = float(np.linalg.norm((p.allocation_matrix @ cmd_pitch_only)[1:3]))
    tau_diag = float(np.linalg.norm((p.allocation_matrix @ cmd_diag_4motor)[1:3]))
    alpha_single = tau_single / p.J_yy
    alpha_diag = tau_diag / p.J_yy

    # 0 -> 60도 기수 꺾기 도달 시간 시뮬레이션 (모터 지연 포함 Bang-Bang 가속 구간 비교)
    def measure_tilt_response(cmd_vec):
        plant.reset()
        ts, degs = [], []
        for k in range(260):
            st = plant.step(cmd_vec, dt)
            ts.append(k * dt * 1000.0)
            degs.append(st.tilt_from_vertical_deg)
        return np.array(ts), np.array(degs)

    t_ms_1, tilt_1 = measure_tilt_response(cmd_pitch_only)
    t_ms_2, tilt_2 = measure_tilt_response(cmd_diag_4motor)

    # ── 검증 4: 전 받음각(0° ~ 180°) 공력 힘 및 꼬리 풍향계 복원 토크 곡선 ───
    aoa_degs = np.linspace(0.0, 180.0, 181)
    speeds_test = [15.0, 24.0]
    aero_curves = {}
    for spd in speeds_test:
        fn_list, fd_list, tau_list = [], [], []
        for deg in aoa_degs:
            rad = math.radians(deg)
            # 기수(-Z_b) 대비 받음각 rad (배면 +X_b 쪽에서 바람 유입: u_b = V*sin(a), w_b = -V*cos(a))
            v_frd = np.array([spd * math.sin(rad), 0.0, -spd * math.cos(rad)])
            fa, ta = plant.compute_aerodynamics_frd(v_frd, np.zeros(3))
            fn_list.append(-fa[0])         # 수직항력 크기 [N]
            fd_list.append(fa[2])          # 축방향 힘 [N]
            tau_list.append(abs(ta[1]))    # 풍향계 피칭 토크 크기 [N·m]
        aero_curves[spd] = (np.array(fn_list), np.array(fd_list), np.array(tau_list))

    # ── 검증 5: 4S 2.0 kg 속도별 수평 정상비행 트림(Trim) 및 카메라 시야 편각 ──
    # 북쪽(+N) 수평 등속 비행 vel_ned = [V, 0, 0] 에서 수직/수평 힘 평형을 만족하는 기수 숙임각 & 스로틀
    trim_speeds = np.linspace(0.5, 27.0, 54)
    trim_tilts, trim_throttles, trim_aoas = [], [], []

    for v_north in trim_speeds:
        vel_ned = np.array([v_north, 0.0, 0.0])

        def residual(vars_x):
            tilt_rad, thr_norm = vars_x[0], vars_x[1]
            # Y축 기준 -tilt_rad 회전 (tilt_rad = 0: 수직 기립, pi/2: 수평 정면)
            R = so3_exp(np.array([0.0, -tilt_rad, 0.0]))
            v_frd = R.T @ vel_ned
            t_each = np.full(4, thr_norm * p.max_motor_thrust_N)
            fp, _, _ = plant.compute_propulsion_frd(t_each, v_frd)
            fa, _ = plant.compute_aerodynamics_frd(v_frd, np.zeros(3))
            acc_ned = np.array([0.0, 0.0, p.g]) + (R @ (fp + fa)) / p.mass_kg
            return [acc_ned[0], acc_ned[2]]

        sol = least_squares(residual, x0=[math.radians(65.0), 0.62], bounds=([0.0, 0.05], [math.pi * 0.5, 1.5]))
        tilt_deg = math.degrees(sol.x[0])
        trim_tilts.append(tilt_deg)
        trim_throttles.append(sol.x[1] * 100.0)
        trim_aoas.append(90.0 - tilt_deg)  # 수평 진행방향(=표적 정면 시선)과 노즈 광축 사이의 편각!

    trim_tilts = np.array(trim_tilts)
    trim_throttles = np.array(trim_throttles)
    trim_aoas = np.array(trim_aoas)

    # 최대 지속 가능 수평 속도 (4S 스로틀 94% 한계 이내)
    feasible_mask = trim_throttles <= 94.0
    v_max_4s = float(trim_speeds[feasible_mask][-1])
    min_thr_idx = int(np.argmin(trim_throttles))

    # 카메라 투영 정합 검증
    cam = NoseCameraSensor(p)
    R_horiz = so3_exp(np.array([0.0, -math.pi * 0.5, 0.0]))
    obs_center = cam.project_instantaneous(np.zeros(3), R_horiz, np.array([30.0, 0.0, 0.0]))
    assert obs_center.in_fov and abs(obs_center.dx_px) < 1e-9 and abs(obs_center.dy_px) < 1e-9

    # ── 검증 요약 그래프 생성 ───────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=140)
    fig.suptitle('2.0 kg / 4S Control-Surface-Free Quad-Tailsitter — 6-DOF System Model Verification',
                 fontsize=14, fontweight='bold')

    # Panel 1: 모터 비대칭 스텝 응답
    ax = axes[0, 0]
    ax.plot(t_hist, np.array(thr_norm_hist) * 100.0, lw=2.4, color='#1f77b4', label='Actual Rotor Thrust')
    ax.axvline(120.0, color='gray', ls='--', lw=1.0, label='Step Down @ 120 ms')
    ax.axhline(p.hover_throttle * 100.0, color='#2ca02c', ls=':', lw=1.5, label=f'4S Hover ({p.hover_throttle*100:.0f}%)')
    ax.set_title('(a) Asymmetric Motor Dynamics (tau_up=25ms, tau_down=50ms)', fontweight='bold')
    ax.set_xlabel('Time [ms]')
    ax.set_ylabel('Normalized Thrust [% of 4S Max]')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=9)

    # Panel 2: 단일축(Wings-Level) vs 4모터 대각선(S^2) 기수 회전 민첩성
    ax = axes[0, 1]
    ax.plot(t_ms_1, tilt_1, lw=2.3, ls='--', color='#d62728',
            label=f'Wings-Level 2-Motor Pitch ({alpha_single:.1f} rad/s²)')
    ax.plot(t_ms_2, tilt_2, lw=2.5, color='#1f77b4',
            label=f'Unlocked 4-Motor Diagonal ({alpha_diag:.1f} rad/s², +41.4%)')
    ax.axhline(60.0, color='black', ls=':', lw=1.1, label='60° Tilt Reference')
    ax.set_title('(b) Nose-Turn Agility at 4S Hover Margin', fontweight='bold')
    ax.set_xlabel('Time [ms]')
    ax.set_ylabel('Nose Tilt Angle [deg]')
    ax.set_ylim(0, 95)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left', fontsize=9)

    # Panel 3: 0~180도 전 받음각 공력 풍향계 토크 vs 4S 모터 조향 한계
    ax = axes[1, 0]
    for spd, col in zip(speeds_test, ['#2ca02c', '#ff7f0e']):
        _, _, tau_c = aero_curves[spd]
        ax.plot(aoa_degs, tau_c, lw=2.3, color=col, label=f'Aero Weathercock Torque @ {spd:.0f} m/s')
    max_tau_pitch_abs = p.arm_length_m * (p.max_motor_thrust_N - p.min_motor_thrust_N)
    ax.axhline(tau_single, color='#d62728', ls='--', lw=1.6,
               label=f'2-Motor Torque @ Hover ({tau_single:.2f} N·m)')
    ax.axhline(max_tau_pitch_abs, color='#9467bd', ls=':', lw=1.6,
               label=f'Absolute 2-Motor Max ({max_tau_pitch_abs:.2f} N·m)')
    ax.set_title('(c) Tail-Fin Weathercock Disturbance vs 4S Motor Torque', fontweight='bold')
    ax.set_xlabel('Total Angle of Attack alpha [deg]')
    ax.set_ylabel('Pitch/Roll Torque Magnitude [N·m]')
    ax.set_xlim(0, 180)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=8.5)

    # Panel 4: 4S 2.0kg 속도별 트림 스로틀 & 노즈 카메라 시야각(VFOV/2) 여유
    ax = axes[1, 1]
    ax2 = ax.twinx()
    l1 = ax.plot(trim_speeds, trim_throttles, lw=2.5, color='#1f77b4', label='Required 4S Throttle [%]')
    l2 = ax.axhline(94.0, color='#1f77b4', ls='--', lw=1.3, label='4S Safe Ceiling (94%)')
    l3 = ax2.plot(trim_speeds, trim_aoas, lw=2.3, color='#d62728', label='Camera Off-Boresight (=AoA) [deg]')
    l4 = ax2.axhline(p.cam_vfov_deg * 0.5, color='#d62728', ls=':', lw=1.6,
                     label=f'Camera Half-VFOV Limit ({p.cam_vfov_deg*0.5:.1f}°)')
    ax.set_title('(d) 2.0 kg / 4S Level-Flight Trim Envelope & Camera FOV', fontweight='bold')
    ax.set_xlabel('Forward Flight Speed [m/s]')
    ax.set_ylabel('4S Throttle [%]', color='#1f77b4')
    ax2.set_ylabel('Target Off-Boresight Angle [deg]', color='#d62728')
    ax.set_ylim(35, 110)
    ax2.set_ylim(0, 90)
    ax.grid(True, alpha=0.3)
    lines = l1 + [l2] + l3 + [l4]
    labels = [ln.get_label() for ln in lines]
    ax.legend(lines, labels, loc='upper right', fontsize=8.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = REPO_ROOT / 'figures' / 'tailsitter_2kg_4s_system_model.png'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)

    print('=== 2.0 kg / 4S Quad-Tailsitter System Model Summary ===')
    print(f'1. Mass & Weight       : {p.mass_kg:.2f} kg ({p.weight_N:.2f} N)')
    print(f'2. 4S Max Total Thrust : {p.max_total_thrust_N:.2f} N ({p.max_motor_thrust_N:.2f} N/motor, TWR = {p.twr:.3f})')
    print(f'3. Hover Drift / SO(3) : alt_err = {alt_drift:.2e} m, ortho_err = {ortho_err:.2e}')
    print(f'4. Steering Agility    : 2-motor = {alpha_single:.1f} rad/s^2 ({tau_single:.3f} N.m) '
          f'vs 4-motor diagonal = {alpha_diag:.1f} rad/s^2 ({tau_diag:.3f} N.m, x{alpha_diag/alpha_single:.3f})')
    print(f'5. Min-Power Cruise    : {trim_speeds[min_thr_idx]:.1f} m/s @ throttle {trim_throttles[min_thr_idx]:.1f}% '
          f'(tilt {trim_tilts[min_thr_idx]:.1f} deg, AoA {trim_aoas[min_thr_idx]:.1f} deg)')
    max_aoa = float(trim_aoas[feasible_mask][-1])
    half_vfov = p.cam_vfov_deg * 0.5
    cmp_sym = '<=' if max_aoa <= half_vfov else '>'
    print(f'6. Max Level Speed(94%): {v_max_4s:.1f} m/s (AoA = {max_aoa:.1f} deg {cmp_sym} Half-VFOV {half_vfov:.1f} deg)')
    print(f'7. Saved Figure        : {out_path}')


if __name__ == '__main__':
    run_verification()
