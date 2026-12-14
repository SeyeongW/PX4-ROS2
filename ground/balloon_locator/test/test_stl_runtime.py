"""Only explicit native profiles retain VTOL policy; preserve all UI controls."""
from copy import deepcopy
import signal
import sys
from types import ModuleType, SimpleNamespace

import pytest

from balloon_locator import stl_runtime


@pytest.fixture
def physical_profile(monkeypatch):
    profile = dict(
        aircraft=stl_runtime.AIRCRAFT_TYPE, data_status='assumed_not_measured',
        mass_kg=2.4, home_world=[-2., 0., .2], home_yaw_world=0.,
        sources={'motor': 'manufacturer test table; chosen propeller'},
        flight_parameters={'max_speed': 1.5, 'continuous_takeoff': True},
    )
    loader = ModuleType('balloon_locator.stl_airframe')
    loader.load_profile = lambda path: profile
    monkeypatch.setitem(sys.modules, loader.__name__, loader)
    return profile


def test_mc_registration_keeps_physics_provenance_without_fw_policy(physical_profile):
    before = deepcopy(physical_profile)
    profile = stl_runtime.multicopter_profile('local.json')
    # These are the actual NUB mission/adapter selectors: no transitions and no
    # old 25g reference profile. Physical simulation uses the unmodified JSON.
    assert not profile.get('flight_parameters', {})
    assert profile['aircraft'] == stl_runtime.AIRCRAFT_TYPE
    assert profile['mass_kg'] == 2.4
    assert profile['data_status'] == 'assumed_not_measured'
    assert profile['home_world'] == [-2., 0., .2]
    assert profile['sources'] == before['sources']
    profile['home_world'][0] = 99.
    assert physical_profile == before


def test_old_aircraft_profile_cannot_be_silently_registered(physical_profile):
    physical_profile['aircraft'] = 'tailsitter_20cm'
    with pytest.raises(ValueError, match='matching_aircraft_profile'):
        stl_runtime.multicopter_profile('old.json')


def test_native_profile_keeps_flight_policy_without_mutating_source(physical_profile):
    physical_profile['native_vtol'] = True
    before = deepcopy(physical_profile)
    profile = stl_runtime.multicopter_profile('native.json')
    assert profile['flight_parameters'] == before['flight_parameters']
    profile['flight_parameters']['max_speed'] = 99.
    assert physical_profile == before


def test_profile_validation_failure_is_not_replaced_by_default(monkeypatch):
    def fail(path):
        raise ValueError('invalid_motor_profile')

    loader = ModuleType('balloon_locator.stl_airframe')
    loader.load_profile = fail
    monkeypatch.setitem(sys.modules, loader.__name__, loader)
    with pytest.raises(ValueError, match='invalid_motor_profile'):
        stl_runtime.multicopter_profile('bad.json')


def test_other_types_keep_original_checks_and_registration_is_restored(physical_profile):
    calls = []

    def original(kind, path=''):
        calls.append((kind, path))
        if kind == 'iris_proxy':
            return {}
        raise ValueError('invalid_aircraft_type')

    module = SimpleNamespace(aircraft_profile=original)
    with pytest.raises(ValueError, match='invalid_aircraft_type'):
        with stl_runtime.register_multicopter_profile(module):
            assert module.aircraft_profile(stl_runtime.AIRCRAFT_TYPE, 'local.json')['mass_kg'] == 2.4
            assert module.aircraft_profile('iris_proxy') == {}
            module.aircraft_profile('unregistered', 'other.json')
    assert module.aircraft_profile is original
    assert calls == [('iris_proxy', ''), ('unregistered', 'other.json')]


@pytest.mark.parametrize('signum', [signal.SIGINT, signal.SIGTERM, None])
def test_adapter_shutdown_finishes_callback_and_propagates_errors(monkeypatch, signum):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor

    signals = (signal.SIGINT, signal.SIGTERM)
    previous = list(map(signal.getsignal, signals))
    received = []

    def receive(executor, timeout_sec=None):
        assert timeout_sec is not None
        node, = executor.get_nodes()
        if signum is None:
            raise RuntimeError('adapter callback failure')
        signal.raise_signal(signum)
        assert rclpy.ok()
        received.append(node.get_name())

    monkeypatch.setattr(SingleThreadedExecutor, 'spin_once', receive)
    args = ['--ros-args', '-p', 'use_sim_time:=true']
    if signum is None:
        with pytest.raises(RuntimeError, match='adapter callback failure'):
            stl_runtime.main_adapter(args)
    else:
        stl_runtime.main_adapter(args)
        assert received == ['jol_mavros_adapter']
    assert not rclpy.ok()
    assert list(map(signal.getsignal, signals)) == previous


@pytest.mark.parametrize('entrypoint,module_name', [
    ('main_mission', 'static_flight'), ('main_adapter', 'mavros_adapter'),
])
@pytest.mark.parametrize('native', [False, True])
def test_wrappers_preserve_reused_node_runtime_guards(monkeypatch, physical_profile, entrypoint, module_name, native):
    physical_profile['native_vtol'] = native
    module = ModuleType('jol_perception.' + module_name)
    original = lambda kind, path='': {}
    module.aircraft_profile = original
    observed = []
    before = deepcopy(physical_profile)

    def main(args=None, *, spin_node=None):
        if entrypoint == 'main_adapter':
            from balloon_locator.ros_utils import spin_node as expected
            assert spin_node is expected
        observed.append(args)
        profile = module.aircraft_profile(stl_runtime.AIRCRAFT_TYPE, 'local.json')
        if entrypoint == 'main_adapter' or native:
            # The adapter must retain the envelope it checks before sending setpoints.
            assert profile['flight_parameters'] == before['flight_parameters']
            profile['flight_parameters']['max_speed'] = 99.
        else:
            assert not profile.get('flight_parameters')
        # A guard in the original node must propagate through the wrapper.
        raise ValueError('simulation_time_required')

    module.main = main
    if entrypoint == 'main_mission':
        import balloon_locator
        monkeypatch.setattr(balloon_locator, 'stl_mission', module, raising=False)
    else:
        package = ModuleType('jol_perception')
        setattr(package, module_name, module)
        monkeypatch.setitem(sys.modules, 'jol_perception', package)
    with pytest.raises(ValueError, match='simulation_time_required'):
        getattr(stl_runtime, entrypoint)(args=['--ros-args'])
    assert observed == [['--ros-args']]
    assert module.aircraft_profile is original
    assert physical_profile == before


@pytest.mark.parametrize('aircraft,fresh,mode,coarse,expected', [
    (stl_runtime.AIRCRAFT_TYPE, True, 'live', False, '기종 미확인'),
    (stl_runtime.AIRCRAFT_TYPE, True, 'live', True, '기종 미확인 · 원거리 저신뢰 좌표 실험 · 접촉 미검증'),
    (stl_runtime.AIRCRAFT_TYPE, True, 'locked_static_terminal', False, '기종 미확인 · 락 좌표 유지(가림)'),
    (stl_runtime.AIRCRAFT_TYPE, False, 'live', False, 'original caption'),
    ('tailsitter20cm_reference', True, 'live', False, 'original caption'),
])
def test_ui_caption_override_preserves_status_detail_and_controls(aircraft, fresh, mode, coarse, expected):
    class Label:
        def text(self):
            return self.value

        def setText(self, value):
            self.value = value

    class Dashboard:
        def __init__(self):
            self.observer_policy = Label()
            self.static_buttons = {'static_preview': SimpleNamespace(setEnabled=lambda value: None)}
            self.node = SimpleNamespace(state_fresh=lambda topic: fresh,
                packets={'static_status': {'aircraft_type': aircraft, 'coordinate_mode': mode,
                                          'coarse_range_experiment': coarse}})
            self.controls_refreshed = False

        def refresh_static_flight(self, now):
            self.controls_refreshed = now
            self.observer_policy.setText('original caption\nOFFBOARD · 비무장\n발사 준비: 대기')

    window = stl_runtime.aircraft_dashboard(Dashboard)()
    window.refresh_static_flight(12.)
    assert window.controls_refreshed == 12.
    assert window.observer_policy.text().endswith(expected + '\nOFFBOARD · 비무장\n발사 준비: 대기')
    assert 'PX4' not in window.observer_policy.text()


@pytest.mark.parametrize('state,nose,expected', [
    (3,[0.,0.,1.],'VTOL MC · 단계 fixed_wing · 기수 수직편차 0.0°'),
    (4,[1.,0.,0.],'VTOL FW · 단계 fixed_wing · 기수 수직편차 90.0°'),
    (None,None,'VTOL 미수신 · 단계 fixed_wing · 기수 수직편차 미수신'),
    (1,[0.,0.,float('nan')],'VTOL 전진 천이 중 · 단계 fixed_wing · 기수 수직편차 미수신'),
])
def test_native_caption_uses_received_state_and_nose_not_requested_stage(state,nose,expected):
    text=['original\ndetail']
    class Dashboard:
        def __init__(self):
            self.node=SimpleNamespace(state_fresh=lambda topic:True, packets={'static_status':{
                'aircraft_type':stl_runtime.AIRCRAFT_TYPE,'native_vtol':True,
                'flight_backend':'mavros_px4','autopilot_connected':True,
                'vtol_state':state,'vtol_stage':'fixed_wing','nose_axis_world':nose}})
            self.static_buttons={'static_preview':SimpleNamespace(setEnabled=lambda value:None)}
            self.observer_policy=SimpleNamespace(text=lambda:text[0],setText=lambda value:text.__setitem__(0,value))
        def refresh_static_flight(self,now):
            pass
    window=stl_runtime.aircraft_dashboard(Dashboard)()
    window.refresh_static_flight(12.)
    assert '모의 · 4로터 테일시터' in text[0]
    assert text[0].endswith(' · '+expected+'\ndetail')


@pytest.mark.parametrize('backend,connected,source', [
    ('mavros_px4', False, '연결 두절'),
    ('mavros_px4', None, '연결 미확인'),
    ('mavros_px4', 1, '연결 미확인'),
    ('native', True, 'Gazebo'),
    (None, True, '출처 미확인'),
])
def test_sim_caption_separates_configured_model_and_live_state(backend, connected, source):
    status = dict(aircraft_type=stl_runtime.AIRCRAFT_TYPE, native_vtol=True,
                  flight_backend='mavros_px4', autopilot_connected=True, vtol_state=4,
                  vtol_stage='fixed_wing', nose_axis_world=[1., 0., 0.])
    text = ['']
    class Dashboard:
        def __init__(self):
            self.node = SimpleNamespace(state_fresh=lambda topic: True, display_fresh=lambda topic: True,
                                        packets={'static_status': status})
            self.static_buttons = {'static_preview': SimpleNamespace(setEnabled=lambda value: None)}
            self.observer_policy = SimpleNamespace(text=lambda: text[0], setText=lambda s: text.__setitem__(0, s))

        def refresh_static_flight(self, now):
            self.observer_policy.setText('original\ndetail')

    window = stl_runtime.aircraft_dashboard(Dashboard)()
    window.refresh_static_flight(1.)
    assert 'VTOL FW' in text[0] and '90.0°' in text[0]
    original = status.copy()
    status.update(vtol_state=3, return_stage='failed_emergency_landing', phase='aborted',
                  simulation_only=True, armed=False, landed_state=1, autopilot_mode='AUTO.LAND')
    window.refresh_static_flight(1.5)
    assert 'VTOL MC' in text[0] and '귀환 실패' in text[0]
    assert 'fixed_wing' not in text[0]
    status.clear()
    status.update(original)
    status.update(flight_backend=backend, autopilot_connected=connected)
    window.refresh_static_flight(2.)
    assert source in text[0] and '모의 · 4로터 테일시터' in text[0] and text[0].endswith('\ndetail')
    assert not any(old in text[0] for old in ('VTOL FW', 'fixed_wing', '기수 수직편차'))
    if backend != 'mavros_px4':
        assert 'PX4' not in text[0]
    status['native_vtol'] = False
    window.refresh_static_flight(3.)
    assert '모의 · 일반 멀티콥터' in text[0] and '테일시터' not in text[0]
    window.node.state_fresh = lambda topic: False
    window.refresh_static_flight(4.)
    assert text[0] == 'original\ndetail'


@pytest.mark.parametrize('status,fresh,expected', [
    (dict(aircraft_type=stl_runtime.AIRCRAFT_TYPE, native_vtol=True, simulation_only=True), True, 'quadtailsitter'),
    (dict(aircraft_type=stl_runtime.AIRCRAFT_TYPE, native_vtol=False, simulation_only=True), True, 'multicopter'),
    (dict(aircraft_type=stl_runtime.AIRCRAFT_TYPE, native_vtol=True, simulation_only=True), False, None),
    (dict(aircraft_type=stl_runtime.AIRCRAFT_TYPE, native_vtol=True), True, None),
    (dict(aircraft_type=stl_runtime.AIRCRAFT_TYPE, native_vtol=True, simulation_only=False), True, None),
    (dict(aircraft_type=stl_runtime.AIRCRAFT_TYPE, native_vtol=1, simulation_only=True), True, None),
    (dict(aircraft_type=stl_runtime.AIRCRAFT_TYPE, simulation_only=True), True, None),
    (dict(aircraft_type='iris_proxy', native_vtol=True, simulation_only=True), True, None),
    ({}, True, None),
])
def test_sim_recording_only_identifies_a_fresh_explicit_profile(status, fresh, expected):
    class Node:
        packets = {'static_status': status}

        def recording_context(self):
            return dict(station_mode='static_flight', ui_source='test')

        def display_fresh(self, key):
            assert key == 'static_status'
            return fresh

    node = stl_runtime.aircraft_experiment_node(Node)()
    assert node.recording_context() == dict(station_mode='static_flight', ui_source='test',
                                            run_kind='simulation', sim_airframe=expected)


def test_ui_entrypoint_preserves_original_shutdown_and_restores_class(monkeypatch):
    class Dashboard:
        pass

    module = ModuleType('jol_perception.experiment_ui')
    module.camera_pixmap = None  # Imported by the Qt wrapper, no image rendered in this stub.
    monkeypatch.setitem(sys.modules, module.__name__, module)
    module.Dashboard = Dashboard
    module.ExperimentNode = type('ExperimentNode', (), {})
    original_node = module.ExperimentNode
    observed = []

    def main(args=None):
        observed.append(args)
        assert issubclass(module.Dashboard, Dashboard)
        assert module.Dashboard is not Dashboard
        assert issubclass(module.ExperimentNode, original_node)
        assert module.ExperimentNode is not original_node
        raise RuntimeError('UI_stopped')

    module.main = main
    package = ModuleType('jol_perception')
    package.experiment_ui = module
    monkeypatch.setitem(sys.modules, 'jol_perception', package)
    with pytest.raises(RuntimeError, match='UI_stopped'):
        stl_runtime.main_ui(args=['--ros-args'])
    assert observed == [['--ros-args']]
    assert module.Dashboard is Dashboard
    assert module.ExperimentNode is original_node


@pytest.mark.parametrize('changes,original_allowed,expected', [
    ({'reason': 'ground_reference_preparation_pending'}, True, False),
    ({'controller_ready': False}, True, False),
    ({'plan_ready': True, 'phase': 'preview_ready'}, True, False),
    ({'reason': 'preview_failed: controller_not_ready'}, True, True),
    ({}, False, False),
    ({'aircraft_type': 'tailsitter20cm_reference', 'plan_ready': True}, True, True),
])
def test_preview_guard_blocks_duplicate_reference_but_allows_valid_retry(changes, original_allowed, expected):
    status = dict(aircraft_type=stl_runtime.AIRCRAFT_TYPE, phase='locked',
                  controller_ready=True, plan_ready=False, reason='')
    status.update(changes)

    class Node:
        packets = {'static_status': status}

        def static_action_allowed(self, action):
            return original_allowed

    node = stl_runtime.aircraft_experiment_node(Node)()
    assert node.static_action_allowed('static_preview') is expected
    # Other requests retain their existing state checks unchanged.
    assert node.static_action_allowed('static_launch') is original_allowed


def test_dashboard_disables_preview_during_auto_reference_then_reenables_retry():
    state = dict(aircraft_type=stl_runtime.AIRCRAFT_TYPE, phase='locked',
                 controller_ready=True, plan_ready=False, reason='ground_reference_preparation_pending')

    class Button:
        enabled = None

        def setEnabled(self, value):
            self.enabled = value

    class Dashboard:
        def __init__(self):
            self.node = SimpleNamespace(state_fresh=lambda topic: True, packets={'static_status': state})
            self.static_buttons = {'static_preview': Button()}
            self.observer_policy = SimpleNamespace(text=lambda: 'caption\ndetail', setText=lambda value: None)

        def refresh_static_flight(self, now):
            self.static_buttons['static_preview'].setEnabled(True)

    window = stl_runtime.aircraft_dashboard(Dashboard)()
    window.refresh_static_flight(1.)
    assert window.static_buttons['static_preview'].enabled is False
    state['reason'] = 'preview_failed: controller_not_ready'
    window.refresh_static_flight(2.)
    assert window.static_buttons['static_preview'].enabled is True
    state.update(plan_ready=True, phase='preview_ready', reason='')
    window.refresh_static_flight(3.)
    assert window.static_buttons['static_preview'].enabled is False
