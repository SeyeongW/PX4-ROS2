"""Reuse NUB's simulation-only mission and UI for the local STL aircraft.

The compatibility identifier preserves local geometry and physical provenance.
Only explicit native VTOL profiles retain transition policy for the mission.
The reused simulation-time/readiness checks remain unchanged.
"""
from contextlib import contextmanager
from copy import deepcopy
import math


AIRCRAFT_TYPE = 'stl_pacer_quad'
AIRCRAFT_LABEL = 'STL/PACER'
SIM_AIRFRAMES = {'quadtailsitter': '4로터 테일시터', 'multicopter': '일반 멀티콥터'}


def multicopter_profile(path, *, keep_flight_parameters=False):
    """Retain FW policy only for an explicit native VTOL profile or the adapter.

    NUB uses a nonempty ``flight_parameters`` mapping to activate its VTOL/FW
    mission. MC trajectory limits are supplied separately as ROS parameters by
    our launch file, within NUB's existing general-MC envelope.

    The MAVROS adapter needs ``flight_parameters`` for its setpoint envelope
    validation, so ``keep_flight_parameters=True`` preserves them.
    """
    from .stl_airframe import load_profile

    profile = deepcopy(load_profile(path))
    if profile.get('aircraft') != AIRCRAFT_TYPE:
        raise ValueError('STL_runtime_requires_matching_aircraft_profile')
    if not (keep_flight_parameters or profile.get('native_vtol') is True):
        profile.pop('flight_parameters', None)
    return profile


@contextmanager
def register_multicopter_profile(module, *, keep_flight_parameters=False):
    """Register one simulation model for the duration of a reused entrypoint."""
    original = module.aircraft_profile

    def aircraft_profile(aircraft_type, path=''):
        if aircraft_type == AIRCRAFT_TYPE:
            return multicopter_profile(path, keep_flight_parameters=keep_flight_parameters)
        return original(aircraft_type, path)

    module.aircraft_profile = aircraft_profile
    try:
        yield
    finally:
        module.aircraft_profile = original


def main_mission(args=None):
    from . import stl_mission

    with register_multicopter_profile(stl_mission):
        return stl_mission.main(args=args)


def main_adapter(args=None):
    from jol_perception import mavros_adapter
    from .ros_utils import spin_node

    with register_multicopter_profile(mavros_adapter, keep_flight_parameters=True):
        return mavros_adapter.main(args=args, spin_node=spin_node)


def preview_retry_ready(status):
    """Lock already requests a preview; don't restart its pending reference step."""
    return (status.get('phase') == 'locked'
            and status.get('controller_ready') is True
            and status.get('plan_ready') is False
            and status.get('reason') != 'ground_reference_preparation_pending')


def sim_airframe(status):
    """The STL model ID is shared. Only the explicit profile flag distinguishes it."""
    if not isinstance(status, dict) or status.get('aircraft_type') != AIRCRAFT_TYPE:
        return None
    native = status.get('native_vtol')
    if type(native) is bool:
        return 'quadtailsitter' if native else 'multicopter'
    return None


def aircraft_experiment_node(base):
    """Apply the same preview guard to buttons, shortcuts and direct UI requests."""
    class AircraftExperimentNode(base):
        def _recording_profile(self):
            status = self.packets.get('static_status', {})
            return sim_airframe(status) if status.get('simulation_only') is True else None

        def recording_context(self):
            context = super().recording_context()
            profile = self._recording_profile() if self.display_fresh('static_status') else None
            context.update(run_kind='simulation', sim_airframe=profile)
            return context

        def recording_update(self, key, previous):
            # 세션 기종은 화면의 최신 상태와 별개다. 같은 상태는 원본 행만 기록한다.
            known = previous.get('sim_airframe')
            if key == 'static_status':
                profile = self._recording_profile()
                if not profile or known in (profile, 'mixed') or not self.display_fresh(key):
                    return None
                return dict(previous, sim_airframe='mixed' if known else profile)
            context = super().recording_update(key, previous)
            if context is not None and known:
                context['sim_airframe'] = known
            return context

        def static_action_allowed(self, action):
            allowed = super().static_action_allowed(action)
            status = self.packets.get('static_status', {})
            if action == 'static_preview' and status.get('aircraft_type') == AIRCRAFT_TYPE:
                return allowed and preview_retry_ready(status)
            return allowed

    return AircraftExperimentNode


def aircraft_dashboard(base):
    """Change only the live aircraft caption; preserve all existing UI actions."""
    class AircraftDashboard(base):
        def refresh_static_flight(self, now):
            super().refresh_static_flight(now)
            status = self.node.packets.get('static_status', {})
            if status.get('aircraft_type') == AIRCRAFT_TYPE:
                # 기체 이름과 단계는 같은 시점의 화면 표본을 사용한다.
                fresh = self.node.state_fresh('static_status')
                if fresh and not preview_retry_ready(status):
                    self.static_buttons['static_preview'].setEnabled(False)
                if status.get('simulation_only') is True:
                    if not self.node.display_fresh('static_status'):
                        if fresh:
                            self.observer_policy.setText('모의 · 상태 시각 갱신 없음 · 새 상태 대기')
                        return
                elif not fresh:
                    return
                text = self.observer_policy.text()
                _, separator, detail = text.partition('\n')
                profile = sim_airframe(status)
                model = SIM_AIRFRAMES.get(profile, '기종 미확인')
                backend = status.get('flight_backend')
                connected = status.get('autopilot_connected')
                if backend == 'mavros_px4':
                    source = 'PX4 · MAVROS'
                    if connected is not True:
                        source += ' · 연결 두절' if connected is False else ' · 연결 미확인'
                else:
                    source = 'Gazebo' if backend == 'native' else '제어 출처 미확인'
                mass = status.get('simulation_mass_kg')
                mass_text = (f'설정 {mass:g} kg' if type(mass) in (int, float) and 0 < mass < math.inf
                             else '질량 미확인')
                label = f'{AIRCRAFT_LABEL} · {mass_text} · {source} · 모의 · {model}'
                if profile == 'quadtailsitter' and backend == 'mavros_px4' and connected is True:
                    actual=status.get('vtol_state')
                    state={1:'전진 천이 중',2:'호버 복귀 중',3:'MC',4:'FW'}.get(actual,'미수신') if type(actual) is int else '미수신'
                    # 귀환이 시작되면 출발 경로의 마지막 단계는 더 이상 현재 상태가 아니다.
                    if status.get('return_stage') or status.get('phase') in ('autopilot_landing', 'aborted'):
                        from jol_perception.experiment_ui import static_phase_display
                        stage = static_phase_display(status, simulation_display=True)[2] or '미확인'
                    else:
                        stage = status.get('vtol_stage') or '미수신'
                    label += f" · VTOL {state} · 단계 {stage}"
                    angle='미수신'
                    nose=status.get('nose_axis_world')
                    if isinstance(nose,(list,tuple)) and len(nose)==3:
                        try:
                            x,y,z=map(float,nose);length=math.sqrt(x*x+y*y+z*z)
                            if math.isfinite(length) and length>0:
                                angle=f'{math.degrees(math.acos(max(-1.,min(1.,z/length)))):.1f}°'
                        except (TypeError,ValueError,OverflowError):
                            pass
                    label += ' · 기수 수직편차 '+angle
                if status.get('coarse_range_experiment') is True:
                    label += ' · 원거리 저신뢰 좌표 실험 · 접촉 미검증'
                if status.get('coordinate_mode') == 'locked_static_terminal':
                    label += ' · 락 좌표 유지(가림)'
                self.observer_policy.setText(label + separator + detail)

    return AircraftDashboard


def main_ui(args=None):
    from jol_perception import experiment_ui
    from .camera_display import camera_dashboard, camera_node

    original = experiment_ui.Dashboard
    original_node = experiment_ui.ExperimentNode
    experiment_ui.Dashboard = camera_dashboard(aircraft_dashboard(original))
    experiment_ui.ExperimentNode = camera_node(aircraft_experiment_node(original_node))
    try:
        # Reuse Qt construction, ROS shutdown and signal handling unchanged.
        return experiment_ui.main(args=args)
    finally:
        experiment_ui.Dashboard = original
        experiment_ui.ExperimentNode = original_node
