"""청주대 제어공학 강의안 기반 2.0 kg / 4S 쿼드 테일시터 고전·현대 브리지 제어 해석 및 설계.

포함된 해석 항목 (첨부 강의자료 1~5장 직접 적용):
  1. 플랜트 전달함수 모델링: 모터 1차 지연 G_m(s)=1/(tau_m*s+1) + 회전 관성 1/(J*s^2)
  2. Routh-Hurwitz 절대안정도 영역: 3차 자세 루프 특성방정식 0 < K_p < K_d / tau_m 증명
  3. 근궤적(Root-Locus) 및 표준형 2차 시스템(wn, zeta, ts, Mp): P 제어의 정착시간 한계 vs 앞섬/각가속도(PD/INDI) 영점 보상
  4. 보드선도(Bode Plot) 상대안정도: 이득여유(GM >= 6 dB), 위상여유(PM 30°~60°), 대역폭(wb) 정량 산출
  5. 외란 시스템 형(Type 0 vs 2-DOF 외란상쇄) + 시간지연(e^{-tau_d s}) 급감속·급선회(1/s^3 포물선 입력) 추종 오차 해결
"""
import math
from pathlib import Path
import sys
import numpy as np
from scipy import signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simulation.tailsitter_igc.params import TailsitterParams


def compute_margins_manual(num, den, w_grid):
    """개루프 전달함수 L(jw)로부터 이득교차주파수(w_gc), 위상여유(PM), 위상교차주파수(w_pc), 이득여유(GM) 계산."""
    _, h = signal.freqs(num, den, worN=w_grid)
    mag = np.abs(h)
    mag_db = 20.0 * np.log10(np.maximum(mag, 1e-12))
    phase_deg = np.unwrap(np.angle(h)) * (180.0 / math.pi)

    # Gain crossover: |L(jw)| = 1 (0 dB)
    idx_gc = int(np.argmin(np.abs(mag_db)))
    w_gc = float(w_grid[idx_gc])
    pm_deg = 180.0 + float(phase_deg[idx_gc])

    # Phase crossover: angle L(jw) = -180 deg
    below_180 = np.where(phase_deg <= -180.0)[0]
    if len(below_180) > 0:
        idx_pc = int(below_180[0])
        w_pc = float(w_grid[idx_pc])
        gm_db = -float(mag_db[idx_pc])
    else:
        w_pc = math.inf
        gm_db = math.inf
    return mag_db, phase_deg, w_gc, pm_deg, w_pc, gm_db


def run_classical_analysis():
    p = TailsitterParams(mass_kg=2.0, battery_cells=4, hover_throttle=0.62)
    J = p.J_yy                     # 0.020 kg·m^2 (피치/롤 관성모멘트)
    tau_m = p.tau_motor_down_s     # 0.050 s (보수적 설계 기준: 감속 시상수 50 ms)

    # ── 1. 개루프 자세 플랜트: G_p(s) = 1 / (J*tau_m*s^3 + J*s^2) = 1000 / (s^2*(s + 20))
    # 각속도 플랜트: G_w(s) = 1 / (J*tau_m*s^2 + J*s) = 1000 / (s*(s + 20))
    k_plant = 1.0 / (J * tau_m)    # 1000.0
    p_motor = 1.0 / tau_m          # 20.0 rad/s

    # ── 2. 근궤적(Root-Locus) 비교: (A) 순정 비례 각속도 루프 vs (B) 각가속도(PD/Lead) 보상 각속도 루프
    gains = np.logspace(-3, 0.4, 400)
    roots_uncomp = []
    roots_comp = []
    # 보상 영점 z_c = 14.0 rad/s (C_w(s) = K * (1 + 0.0714 s) -> 근궤적을 왼쪽 실수축 -35 부근으로 견인)
    t_deriv = 0.032  # 각가속도 피드백 비율 (INDI 등가 미분시간)
    for k in gains:
        # (A) 1 + k * 1000 / (s*(s+20)) = 0 -> s^2 + 20 s + 1000 k = 0
        r_u = np.roots([1.0, p_motor, k_plant * k])
        roots_uncomp.append(r_u)
        # (B) 1 + k * (1 + t_deriv*s) * 1000 / (s*(s+20)) = 0 -> s^2 + (20 + 1000*k*t_deriv)s + 1000*k = 0
        r_c = np.roots([1.0, p_motor + k_plant * k * t_deriv, k_plant * k])
        roots_comp.append(r_c)
    roots_uncomp = np.array(roots_uncomp)
    roots_comp = np.array(roots_comp)

    # 대표 설계점 비교:
    # (A) 순정 각속도 P게인 K_w = 0.20 -> wn = 14.14 rad/s, zeta = 0.707, ts = 4/(10) = 0.40 s
    kw_std = 0.20
    wn_std = math.sqrt(k_plant * kw_std)
    zeta_std = p_motor / (2.0 * wn_std)
    ts_std = 4.0 / (zeta_std * wn_std)
    mp_std = 100.0 * math.exp(-math.pi * zeta_std / math.sqrt(1.0 - zeta_std ** 2))

    # (B) 각가속도(INDI 등가) 보상 K_w = 1.25 -> wn = 35.36 rad/s, 2*zeta*wn = 20 + 40 = 60 -> zeta = 0.849, ts = 4/30 = 0.133 s!
    kw_enh = 1.25
    wn_enh = math.sqrt(k_plant * kw_enh)
    zeta_enh = (p_motor + k_plant * kw_enh * t_deriv) / (2.0 * wn_enh)
    ts_enh = 4.0 / (zeta_enh * wn_enh)
    mp_enh = 100.0 * math.exp(-math.pi * zeta_enh / math.sqrt(max(1e-6, 1.0 - zeta_enh ** 2)))

    # ── 3. 자세 루프 보드선도(Bode Plot) 상대안정도 비교 ──────────────────────
    # 플랜트 G_p(s) = 1000 / (s^3 + 20 s^2)
    # Routh 조건: K_p < 20 * K_d
    w_grid = np.logspace(-0.5, 2.5, 800)

    # Case 1: 과도한 비례게인 PD (K_d = 0.22, K_p = 3.6 -> Routh 한계 4.4 에 근접 -> 작은 위상여유!)
    kd_weak, kp_weak = 0.22, 3.60
    num_l1 = [k_plant * kd_weak, k_plant * kp_weak]
    den_l1 = [1.0, p_motor, 0.0, 0.0]
    mag1, ph1, wgc1, pm1, wpc1, gm1 = compute_margins_manual(num_l1, den_l1, w_grid)

    # Case 2: 앞섬 보상기(Lead Compensator + PD, PDF 5장 설계법: alpha = 0.15, T_lead = 0.08)
    # C_lead(s) = (K_d s + K_p) * (1 + T_lead s) / (1 + alpha * T_lead s)
    kd_lead, kp_lead = 0.35, 3.60
    t_lead, alpha_lead = 0.075, 0.15
    num_l2 = np.polymul([k_plant * kd_lead, k_plant * kp_lead], [t_lead, 1.0])
    den_l2 = np.polymul([1.0, p_motor, 0.0, 0.0], [alpha_lead * t_lead, 1.0])
    mag2, ph2, wgc2, pm2, wpc2, gm2 = compute_margins_manual(num_l2, den_l2, w_grid)

    # ── 4. 시간영역 시뮬레이션: 자세 계단 입력(25°) + 고속 꼬리핀 맞바람 외란(-0.45 N·m @ t=0.65s) + 4S 포화
    dt = 0.001
    t_sim = np.arange(0.0, 1.6, dt)
    ref_deg = 25.0
    ref_rad = math.radians(ref_deg)
    tau_max_4s = 2.0 * math.sqrt(2.0) * p.arm_length_m * min(
        p.max_motor_thrust_N - p.hover_thrust_per_motor_N,
        p.hover_thrust_per_motor_N - p.min_motor_thrust_N,
    )  # 4모터 대각선 가용 최대 조향 토크 (2*sqrt(2)*L*d_avail = 1.020 N·m)

    def sim_attitude_loop(mode: str):
        theta, omega, tau_act = 0.0, 0.0, 0.0
        integ = 0.0
        omega_prev = 0.0
        omega_dot_filt = 0.0
        tau_est = 0.0
        tau_est_filt = 0.0
        out_deg = []
        alpha_f = (2.0 * math.pi * 60.0 * dt) / (1.0 + 2.0 * math.pi * 60.0 * dt)

        # 안정 범위(K_p < 20*K_d) 내의 표준 캐스케이드/PI-D 게인: K_p = 2.6, K_d = 0.36 (PM ~ 52 deg)
        kp_c, kd_c = 2.60, 0.36

        for t in t_sim:
            # t >= 0.65s 에서 고속 급선회 꼬리핀 맞바람 외란 토크 -0.45 N·m 인가
            w_dist = -0.45 if t >= 0.65 else 0.0
            err = ref_rad - theta

            if mode == 'pd_type0':
                # 강의안 5장 PI-D (적분 없음 = 외란에 대해 0형 시스템 -> e_ss = W_0 / K_p = 9.9 deg 발생!)
                u_unsat = kp_c * err - kd_c * omega
                u_sat = float(np.clip(u_unsat, -tau_max_4s, tau_max_4s))
            elif mode == 'pid_no_aw':
                # 외란 제거하려고 적분게인 K_i 를 넣었지만 Anti-windup 없는 일반 PID (위상여유 감소 + 포화 오버슈트)
                ki_c = 12.0
                integ += err * dt
                u_unsat = kp_c * err + ki_c * integ - kd_c * omega
                u_sat = float(np.clip(u_unsat, -tau_max_4s, tau_max_4s))
            else:
                # 정석 INDI (구동기 모델 동기화 추정치 tau_est_filt + 자이로 각가속도 오차 피드백, 임계감쇠 배치)
                omega_cmd = float(np.clip(5.2 * err, -10.0, 10.0))
                omega_dot_des = 26.0 * (omega_cmd - omega)
                u_unsat = tau_est_filt + J * (omega_dot_des - omega_dot_filt)
                u_sat = float(np.clip(u_unsat, -tau_max_4s, tau_max_4s))

            # 물리 플랜트 적분: 모터 1차 지연 + 회전 관성
            tau_act += ((u_sat - tau_act) / tau_m) * dt
            omega_dot_true = (tau_act + w_dist) / J
            omega += omega_dot_true * dt
            theta += omega * dt

            # INDI 용 구동기 모델 추정 및 자이로 각가속도 동기화 LPF (45 Hz)
            tau_est += ((u_sat - tau_est) / tau_m) * dt
            tau_est_filt = (1.0 - alpha_f) * tau_est_filt + alpha_f * tau_est
            est_dot = (omega - omega_prev) / dt
            omega_prev = omega
            omega_dot_filt = (1.0 - alpha_f) * omega_dot_filt + alpha_f * est_dot
            out_deg.append(math.degrees(theta))

        return np.array(out_deg)

    y_pd = sim_attitude_loop('pd_type0')
    y_pid_windup = sim_attitude_loop('pid_no_aw')
    y_indi = sim_attitude_loop('2dof_indi_aw')

    # ── 5. 강의안 2장 p.76~80 확장: 시간지연(tau_d) + 급감속/급선회 표적 추적 시뮬레이션
    dt_t = 0.002
    t_track = np.arange(0.0, 10.0, dt_t)
    tau_d = 0.14  # 140 ms 총 파이프라인 지연
    delay_steps = int(round(tau_d / dt_t))

    # 표적 궤적: 0~5초 등속(10 m/s, Ramp 입력) -> 5~6.2초 급브레이크(-11 m/s^2) -> 6.2~8.0초 급선회 가속(+9 m/s^2)
    p_tar = np.zeros_like(t_track)
    v_tar = np.zeros_like(t_track)
    a_tar = np.zeros_like(t_track)
    v_cur, p_cur = 10.0, 1.0
    for i, tt in enumerate(t_track):
        if tt < 5.0:
            acc = 0.0
        elif tt < 6.2:
            acc = -11.0
        elif tt < 8.0:
            acc = +9.0
        else:
            acc = 0.0
        a_tar[i] = acc
        p_tar[i] = p_cur
        v_tar[i] = v_cur
        v_cur += acc * dt_t
        p_cur += v_cur * dt_t

    def sim_delay_tracking(mode: str):
        p_uav, v_uav = 0.0, 8.0
        # 슬라이드 식(11): tau_v * dV_uav/dt + V_uav = V_cmd (4S 가속 한계 +-12.4 m/s^2 반영)
        tau_v = 0.25 if mode != 'proposed_2nd_pred' else 0.07
        k_ff = 1.05
        kp_t = 2.0
        kd_t = 0.70
        # 슬라이드 p.79 식(19): tau_pred = (1 - K_FF + K_p * tau_d) / K_p
        tau_pred_1st = (1.0 - k_ff + kp_t * tau_d) / kp_t

        err_hist = []
        for i in range(len(t_track)):
            idx_d = max(0, i - delay_steps)
            pt_d, vt_d, at_d = p_tar[idx_d], v_tar[idx_d], a_tar[idx_d]

            if mode == 'no_pred':
                v_cmd = 1.0 * vt_d + kp_t * (pt_d - p_uav) + kd_t * (vt_d - v_uav)
            elif mode == 'slide_1st_pred':
                p_pred = pt_d + tau_pred_1st * vt_d
                v_cmd = k_ff * vt_d + kp_t * (p_pred - p_uav) + kd_t * (vt_d - v_uav)
            else:
                # 제안 2차 테일러 지연 예측 + 내부 시상수(tau_v) 상쇄 가속도 피드포워드
                p_pred2 = pt_d + tau_d * vt_d + 0.5 * (tau_d ** 2) * at_d
                v_pred2 = vt_d + tau_d * at_d
                v_cmd = 1.0 * v_pred2 + tau_v * at_d + 3.2 * (p_pred2 - p_uav) + 0.9 * (v_pred2 - v_uav)

            dv = (v_cmd - v_uav) / tau_v
            dv = float(np.clip(dv, -12.4, 12.4))
            v_uav += dv * dt_t
            p_uav += v_uav * dt_t
            err_hist.append(abs(p_tar[i] - p_uav))
        return np.array(err_hist)

    err_no_pred = sim_delay_tracking('no_pred')
    err_slide_1st = sim_delay_tracking('slide_1st_pred')
    err_prop_2nd = sim_delay_tracking('proposed_2nd_pred')

    # ── 6. 4-Panel 제어공학 해석 종합 그래프 출력 ────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.0), dpi=140)
    fig.suptitle('2.0 kg / 4S Quad-Tailsitter — Classical Control Stability, Bode & Delay-Maneuver Analysis',
                 fontsize=13.5, fontweight='bold')

    # (a) Root-Locus
    ax = axes[0, 0]
    ax.plot(roots_uncomp[:, 0].real, roots_uncomp[:, 0].imag, '--', color='#d62728', lw=2.0,
            label='P-Only Rate Loop (Re fixed at -10 -> ts=0.40s wall)')
    ax.plot(roots_uncomp[:, 1].real, roots_uncomp[:, 1].imag, '--', color='#d62728', lw=2.0)
    ax.plot(roots_comp[:, 0].real, roots_comp[:, 0].imag, '-', color='#1f77b4', lw=2.4,
            label='PD / INDI Accel-FB (Zero pulls locus left -> ts=0.13s)')
    ax.plot(roots_comp[:, 1].real, roots_comp[:, 1].imag, '-', color='#1f77b4', lw=2.4)
    ax.scatter([0.0, -p_motor], [0.0, 0.0], marker='x', s=90, color='black', zorder=5, label='Open-Loop Poles (0, -20)')
    ax.scatter([-1.0 / t_deriv], [0.0], marker='o', s=80, facecolors='none', edgecolors='#1f77b4', lw=2.0,
               zorder=5, label=f'Compensator Zero (-{1.0/t_deriv:.1f})')
    ax.axvline(0.0, color='black', lw=1.0)
    ax.axhline(0.0, color='black', lw=0.8)
    ax.axvspan(0.0, 8.0, color='#ffcccc', alpha=0.35, label='Unstable RHP')
    ax.set_xlim(-55, 6)
    ax.set_ylim(-35, 35)
    ax.set_title('(a) Inner Rate-Loop Root-Locus (PDF 4 Method)', fontweight='bold')
    ax.set_xlabel('Real Axis sigma [rad/s]')
    ax.set_ylabel('Imaginary Axis j*omega_d [rad/s]')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left', fontsize=8.2)

    # (b) Bode Plot (Magnitude & Phase Margin)
    ax = axes[0, 1]
    ax_ph = ax.twinx()
    l1 = ax.semilogx(w_grid, mag1, '--', color='#d62728', lw=1.9,
                     label=f'Uncomp PD |G| (PM={pm1:.1f}° < 30°)')
    l2 = ax.semilogx(w_grid, mag2, '-', color='#1f77b4', lw=2.3,
                     label=f'Lead-Comp |G| (PM={pm2:.1f}° in [30°,60°])')
    ax.axhline(0.0, color='gray', ls=':', lw=1.0)
    l3 = ax_ph.semilogx(w_grid, ph1, ':', color='#ff7f0e', lw=1.7, label='Uncomp Phase [deg]')
    l4 = ax_ph.semilogx(w_grid, ph2, '-.', color='#2ca02c', lw=1.9, label='Lead-Comp Phase [deg]')
    ax_ph.axhline(-180.0, color='black', ls='--', lw=1.0)
    ax.set_ylim(-60, 60)
    ax_ph.set_ylim(-270, -60)
    ax.set_title('(b) Attitude Open-Loop Bode Plot & Phase Margin (PDF 3 & 5)', fontweight='bold')
    ax.set_xlabel('Frequency omega [rad/s]')
    ax.set_ylabel('Magnitude [dB]', color='#1f77b4')
    ax_ph.set_ylabel('Phase [deg]', color='#2ca02c')
    ax.grid(True, which='both', alpha=0.3)
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [ln.get_label() for ln in lines], loc='upper right', fontsize=8.0)

    # (c) Step (25 deg) + Tail-Fin Disturbance (@ 0.65s) + 4S Saturation
    ax = axes[1, 0]
    ax.axhline(ref_deg, color='black', ls=':', lw=1.3, label='25° Attitude Command')
    ax.axvline(0.65, color='gray', ls='--', lw=1.2, label='Tail-Fin Wind Torque (-0.45 N·m @ 0.65s)')
    ax.plot(t_sim, y_pd, '--', color='#d62728', lw=2.1,
            label=f'Type-0 PD (Wind Steady Error {abs(ref_deg - y_pd[-1]):.1f}°)')
    ax.plot(t_sim, y_pid_windup, '-.', color='#ff7f0e', lw=2.0, label='High-Ki PID w/o Anti-Windup (Overshoot)')
    ax.plot(t_sim, y_indi, '-', color='#1f77b4', lw=2.5,
            label=f'2-DOF Accel-FB / INDI (Wind Error {abs(ref_deg - y_indi[-1]):.2f}°)')
    ax.set_title('(c) 25° Step + Tail-Fin Wind Disturbance (PDF 2 & 5)', fontweight='bold')
    ax.set_xlabel('Time [sec]')
    ax.set_ylabel('Nose Pitch Tilt Angle [deg]')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right', fontsize=8.1)

    # (d) Delay + Evasive Braking/Turning Target Tracking Error (PDF 2 p.76-80 Extension)
    ax = axes[1, 1]
    ax.axvspan(5.0, 8.0, color='#fff2cc', alpha=0.6, label='Target Hard-Brake (-11 m/s²) & Break-Turn')
    ax.plot(t_track, err_no_pred, ':', color='gray', lw=1.9, label='No Delay Pred (tau_pred=0 -> Constant Lag)')
    ax.plot(t_track, err_slide_1st, '--', color='#d62728', lw=2.2,
            label='Slide p.79 1st-Order Pred (0m on CV, Spikes on Brake!)')
    ax.plot(t_track, err_prop_2nd, '-', color='#1f77b4', lw=2.5,
            label='Proposed 2nd-Order Accel-FF + Fast Inner Loop')
    ax.set_title('(d) Delay (140ms) + Evasive Target Error (PDF 2 p.80 Ext.)', fontweight='bold')
    ax.set_xlabel('Time [sec]')
    ax.set_ylabel('Position Tracking Error |e(t)| [m]')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left', fontsize=8.0)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_fig = REPO_ROOT / 'figures' / 'tailsitter_classical_control_analysis.png'
    plt.savefig(out_fig)
    plt.close(fig)

    print('=== Classical Control Engineering Analysis (2.0 kg / 4S Tailsitter) ===')
    print(f'1. Plant TF          : G_p(s) = {k_plant:.0f} / (s^2 * (s + {p_motor:.1f}))')
    print(f'2. Routh Stability   : 0 < K_p < {p_motor:.1f} * K_d  (for tau_m = {tau_m*1000:.0f} ms)')
    print(f'3. Inner Rate Loop   : P-only (wn={wn_std:.1f}, zeta={zeta_std:.2f}, ts={ts_std:.3f}s, Mp={mp_std:.1f}%) '
          f'-> Accel-FB/INDI (wn={wn_enh:.1f}, zeta={zeta_enh:.2f}, ts={ts_enh:.3f}s, Mp={mp_enh:.2f}%)')
    print(f'4. Attitude Bode     : Uncomp PD (w_gc={wgc1:.1f} rad/s, PM={pm1:.1f} deg, GM={gm1:.1f} dB) '
          f'-> Lead-Comp (w_gc={wgc2:.1f} rad/s, PM={pm2:.1f} deg, GM={gm2:.1f} dB)')
    print(f'5. Wind Disturbance  : PD steady error = {abs(ref_deg - y_pd[-1]):.2f} deg vs INDI = {abs(ref_deg - y_indi[-1]):.3f} deg')
    print(f'6. Delay+Brake Peak  : No-Pred CV err={err_no_pred[2400]:.3f}m | Slide-1st CV={err_slide_1st[2400]:.4f}m, '
          f'BrakePeak={np.max(err_slide_1st[2500:]):.2f}m | Proposed BrakePeak={np.max(err_prop_2nd[2500:]):.2f}m')
    print(f'7. Saved Figure      : {out_fig}')


if __name__ == '__main__':
    run_classical_analysis()
