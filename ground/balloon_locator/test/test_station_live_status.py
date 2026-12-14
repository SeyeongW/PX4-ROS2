"""Read-only MAVLink display: real codec, fake FC, no hardware or SSH access."""
import json
import inspect
import io
import math
import os
import select
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest
from pymavlink.dialects.v20 import common as M

from balloon_locator import station_live_status as live


def packed(*messages, system=1, component=1):
    codec = M.MAVLink(None, srcSystem=system, srcComponent=component)
    return b''.join(message.pack(codec) for message in messages)


def heartbeat():
    return M.MAVLink_heartbeat_message(19, M.MAV_AUTOPILOT_PX4,
        M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 4 << 16, M.MAV_STATE_STANDBY, 3)


def odometry(stamp=1000, reset=0, frame=M.MAV_FRAME_LOCAL_NED, x=1.):
    return M.MAVLink_odometry_message(stamp, frame, M.MAV_FRAME_LOCAL_NED,
        x, 2., -3., [1., 0., 0., 0.], .1, .2, .3, 0., 0., 0.,
        [0.] * 21, [0.] * 21, reset, M.MAV_ESTIMATOR_TYPE_AUTOPILOT, 100)


def estimator(stamp=1000, flags=None):
    if flags is None:
        flags = M.ESTIMATOR_VELOCITY_HORIZ | M.ESTIMATOR_POS_HORIZ_REL
    return M.MAVLink_estimator_status_message(stamp, flags, 0., 0., 0., 0., 0., 0., 0., 0.)


def sys_status(voltage=12000, current=125, remaining=80):
    return M.MAVLink_sys_status_message(0, 0, 0, 0, voltage, current, remaining,
                                      0, 0, 0, 0, 0, 0)


@pytest.mark.parametrize('component,bit', [
    ('gyro', M.MAV_SYS_STATUS_SENSOR_3D_GYRO),
    ('accel', M.MAV_SYS_STATUS_SENSOR_3D_ACCEL),
    ('mag', M.MAV_SYS_STATUS_SENSOR_3D_MAG),
    ('baro', M.MAV_SYS_STATUS_SENSOR_ABSOLUTE_PRESSURE),
    ('gps', M.MAV_SYS_STATUS_SENSOR_GPS),
    ('rc', M.MAV_SYS_STATUS_SENSOR_RC_RECEIVER),
    ('battery', M.MAV_SYS_STATUS_SENSOR_BATTERY),
    ('motor_outputs', M.MAV_SYS_STATUS_SENSOR_MOTOR_OUTPUTS),
])
def test_sensor_health_decodes_selected_fc_bits_without_claiming_motor_rpm(component, bit):
    state = live.FCStatus(1, 1)
    message = sys_status()
    message.onboard_control_sensors_present = bit
    message.onboard_control_sensors_enabled = bit
    message.onboard_control_sensors_health = bit
    state.feed(packed(heartbeat(), message), 10.)
    packet = state.snapshot(10.25, None)
    status = packet['sensor_health']
    assert status['age_sec'] == .25
    assert set(status['components']) == {'gyro', 'accel', 'mag', 'baro', 'gps', 'rc', 'battery', 'motor_outputs'}
    for name, flags in status['components'].items():
        assert flags == dict(present=name == component, enabled=name == component, healthy=name == component)
    assert packet['motors'] is None and packet['tx_bytes'] == 0
    json.dumps(packet, allow_nan=False)


def test_sensor_health_keeps_disabled_fault_and_age_distinct_from_live_heartbeat():
    state = live.FCStatus(1, 1)
    assert live.empty_status()['sensor_health'] is None
    message = sys_status()
    message.onboard_control_sensors_present = (M.MAV_SYS_STATUS_SENSOR_RC_RECEIVER
        | M.MAV_SYS_STATUS_SENSOR_GPS | M.MAV_SYS_STATUS_SENSOR_MOTOR_OUTPUTS)
    message.onboard_control_sensors_enabled = M.MAV_SYS_STATUS_SENSOR_GPS
    message.onboard_control_sensors_health = M.MAV_SYS_STATUS_SENSOR_RC_RECEIVER
    state.feed(packed(message, system=2), 1.)
    assert state.snapshot(1., None)['sensor_health'] is None
    state.feed(packed(heartbeat(), message), 2.)
    state.feed(packed(heartbeat()), 8.)
    packet = state.snapshot(8., None)
    health = packet['sensor_health']
    assert packet['connected'] and health['age_sec'] == 6.
    assert health['components']['rc'] == dict(present=True, enabled=False, healthy=True)
    assert health['components']['gps'] == dict(present=True, enabled=True, healthy=False)
    assert health['components']['motor_outputs'] == dict(present=True, enabled=False, healthy=False)
    assert packet['motors'] is None


def gps(stamp=1000, fix=3, satellites=12, **change):
    message = M.MAVLink_gps_raw_int_message(stamp, fix, 370000000, 1270000000,
        50000, 125, 170, 0, 65535, satellites, h_acc=700, v_acc=1100)
    for key, value in change.items():
        setattr(message, key, value)
    return message


def home(latitude=370000000, longitude=1270000000, altitude=50000, stamp=0):
    return M.MAVLink_home_position_message(latitude, longitude, altitude,
        0., 0., 0., [1., 0., 0., 0.], 0., 0., 0., stamp)


def global_position(stamp=1000, latitude=370004500, longitude=1270000000,
                    altitude=60000, relative=999000):
    return M.MAVLink_global_position_int_message(stamp, latitude, longitude,
        altitude, relative, 300, 400, -125, 65535)


def test_observation_ids_identify_new_accepted_source_samples_not_snapshot_ticks():
    state = live.FCStatus(1, 1)
    assert live.empty_status()['observation_ids'] == {}
    assert state.snapshot(9., None)['observation_ids'] == {}
    state.feed(packed(heartbeat(), sys_status(), gps(), home(stamp=1000)), 10.)
    first = state.snapshot(10.25, None)['observation_ids']
    assert first == {kind: [0, 10.] for kind in ('HEARTBEAT', 'SYS_STATUS', 'GPS_RAW_INT', 'HOME_POSITION')}
    assert state.snapshot(11., None)['observation_ids'] == first
    state.feed(packed(heartbeat()), 11.5)
    expected = dict(first, HEARTBEAT=[0, 11.5])
    assert state.snapshot(11.5, None)['observation_ids'] == expected
    state.feed(packed(gps(), home(stamp=1000)), 11.6)
    state.feed(packed(sys_status(), system=2), 11.6)
    assert state.snapshot(11.6, None)['observation_ids'] == expected
    state.feed(packed(gps(stamp=2000)), 11.7)
    expected['GPS_RAW_INT'] = [0, 11.7]
    assert state.snapshot(11.7, None)['observation_ids'] == expected
    # Metadata is detached from collector storage and is not a validity refresh.
    later = state.snapshot(20., None)
    assert later['observation_ids'] == expected and not later['connected']
    later['observation_ids']['HEARTBEAT'][0] = 999
    assert state.snapshot(20., None)['observation_ids'] == expected


def test_observation_ids_clear_uncertain_home_and_change_epoch_after_confirmed_reboot():
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), gps(), home(stamp=1000), global_position(1000)), 1.)
    old_ids = state.snapshot(1., None)['observation_ids']
    state.feed(packed(heartbeat(), global_position(100)), 5.)
    pending_ids = state.snapshot(5., None)['observation_ids']
    assert state.restart_pending and 'HOME_POSITION' not in pending_ids
    assert pending_ids['GLOBAL_POSITION_INT'] == old_ids['GLOBAL_POSITION_INT']
    state.feed(packed(global_position(200)), 5.1)
    state.feed(packed(global_position(400)), 5.3)
    assert state.snapshot(5.3, None)['observation_ids'] == {'GLOBAL_POSITION_INT': [1, 5.3]}
    state.feed(packed(heartbeat(), home(stamp=500)), 5.4)
    assert state.snapshot(5.4, None)['observation_ids'] == {
        'GLOBAL_POSITION_INT': [1, 5.3], 'HEARTBEAT': [1, 5.4], 'HOME_POSITION': [1, 5.4]}


def test_fc_home_distance_and_altitude_use_global_reference_not_camera_or_relative_field():
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), gps(), home(), global_position()), 10.)
    packet = state.snapshot(10.2, None)
    assert packet['gps']['fix_name'] == 'GPS_FIX_TYPE_3D_FIX'
    assert packet['gps']['satellites'] == 12 and packet['gps']['valid']
    assert packet['gps']['hdop'] == 1.25
    assert packet['gps']['horizontal_accuracy_m'] == pytest.approx(.7)
    assert packet['global_position']['ground_speed_m_s'] == 5.
    assert packet['global_position']['vertical_speed_m_s'] == 1.25  # Up positive.
    assert packet['global_position']['heading_deg'] is None
    assert packet['global_position']['relative_altitude_m'] == 999.
    assert packet['home']['altitude_msl_m'] == 50.
    relative = packet['home_relative']
    assert relative['horizontal_distance_m'] == pytest.approx(50.04, abs=.02)
    assert relative['altitude_m'] == 10.
    assert relative['valid'] and relative['reason'] == 'ok'
    assert relative['age_sec'] == pytest.approx(.2)
    assert packet['motors'] is None  # ARMED or PWM cannot prove physical RPM.
    assert packet['tx_bytes'] == 0
    json.dumps(packet, allow_nan=False)


def test_fc_reboot_clears_old_home_only_after_progressing_boot_clock_evidence():
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), gps(1000000), home(stamp=1000000),
                      global_position(1000)), 1.)
    state.feed(packed(heartbeat(), global_position(100, altitude=110000),
                      home(altitude=100000, stamp=100000)), 5.)
    assert state.restart_pending and state.epoch == 0
    assert not state.snapshot(5., None)['home_relative']['valid']
    state.feed(packed(global_position(200, altitude=110000)), 5.1)
    state.feed(packed(global_position(400, altitude=110000)), 5.3)
    assert not state.restart_pending and state.epoch == 1
    packet = state.snapshot(5.3, None)
    assert packet['home'] is None and not packet['home_relative']['valid']
    # A HOME seen during uncertain continuity is not carried into the new epoch.
    state.feed(packed(heartbeat(), gps(500000), home(altitude=100000, stamp=500000),
                      global_position(500, altitude=110000)), 5.4)
    packet = state.snapshot(5.4, None)
    assert packet['home_relative']['valid']
    assert packet['home_relative']['altitude_m'] == 10.
    assert packet['home']['age_sec'] == 0.


def test_one_out_of_order_boot_sample_never_refreshes_or_resets_the_reference():
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), gps(10000000), home(stamp=10000000),
                      global_position(10000)), 1.)
    state.feed(packed(heartbeat(), global_position(100)), 5.)
    assert state.restart_pending and state.epoch == 0
    assert state.received['GLOBAL_POSITION_INT'] == 1.
    state.feed(packed(heartbeat(), global_position(11000), gps(11000000)), 5.1)
    assert not state.restart_pending and state.epoch == 0
    packet = state.snapshot(5.1, None)
    assert packet['home'] is None and not packet['home_relative']['valid']
    state.feed(packed(home(stamp=10000000)), 5.2)
    assert state.snapshot(5.2, None)['home_relative']['valid']


def test_fast_boot_clock_catchup_does_not_resurrect_previous_home():
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), gps(1000000), home(stamp=1000000), global_position(1000)), 1.)
    state.feed(packed(heartbeat(), global_position(100), home(altitude=100000, stamp=100000)), 5.)
    state.feed(packed(heartbeat(), global_position(2000, altitude=110000), gps(2000000)), 7.)
    assert not state.restart_pending and state.epoch == 0  # not enough evidence to declare reboot
    packet = state.snapshot(7., None)
    assert packet['home'] is None and not packet['home_relative']['valid']
    state.feed(packed(home(altitude=100000, stamp=100000)), 7.1)
    assert state.snapshot(7.1, None)['home_relative']['altitude_m'] == 10.


def test_replayed_batch_or_live_out_of_order_frames_do_not_confirm_reboot():
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), home(stamp=10000000), global_position(10000)), 1.)
    state.feed(packed(global_position(100), global_position(200), global_position(400)), 1.1)
    assert not state.restart_pending and state.epoch == 0
    state.feed(packed(heartbeat(), global_position(100), global_position(200),
                      global_position(400)), 5.)
    assert state.restart_pending and state.epoch == 0
    state.feed(packed(global_position(400)), 5.3)
    assert state.restart_pending and state.epoch == 0  # duplicate does not advance
    state.feed(packed(global_position(10000)), 5.4)
    assert state.restart_pending and state.epoch == 0  # old accepted packet cannot clear suspicion
    assert state.received['GLOBAL_POSITION_INT'] == 1.


def test_unselected_fc_boot_regression_cannot_reset_status():
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), home(stamp=10000000), global_position(10000)), 1.)
    for now, stamp in ((5., 100), (5.1, 200), (5.3, 400)):
        state.feed(packed(heartbeat(), global_position(stamp), system=2), now)
    assert not state.restart_pending and state.epoch == 0
    assert state.last['HOME_POSITION'].altitude == 50000


def test_home_is_static_but_global_replay_and_connection_age_do_not_stay_current():
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), gps(), home(), global_position()), 1.)
    state.feed(packed(heartbeat(), gps(2000), global_position(2000)), 101.)
    packet = state.snapshot(101., None)
    assert packet['home']['age_sec'] == 100.
    assert packet['home_relative']['valid'] and packet['home_relative']['age_sec'] == 0.
    # A duplicate FC timestamp cannot refresh its observation through a live link.
    state.feed(packed(heartbeat(), gps(3000), global_position(2000)), 103.1)
    packet = state.snapshot(103.1, None)
    assert packet['connected'] and packet['global_position']['age_sec'] == pytest.approx(2.1)
    assert not packet['home_relative']['valid']
    assert packet['home_relative']['reason'] == 'global_position_stale'
    assert not state.snapshot(106., None)['home_relative']['valid']


def test_home_can_be_updated_without_optional_timestamp_and_wraps_dateline():
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), gps(), home(0, 1799999000, 10000),
        global_position(latitude=0, longitude=-1799999000, altitude=8000)), 1.)
    relative = state.snapshot(1., None)['home_relative']
    assert relative['horizontal_distance_m'] == pytest.approx(22.24, abs=.02)
    assert relative['altitude_m'] == -2.
    state.feed(packed(home(0, -1799999000, 7000)), 1.1)
    relative = state.snapshot(1.1, None)['home_relative']
    assert relative['horizontal_distance_m'] == 0.
    assert relative['altitude_m'] == 1.


@pytest.mark.parametrize('system,component', [(2, 1), (1, 2)])
def test_home_and_gps_wrong_sources_stay_unknown(system, component):
    state = live.FCStatus(1, 1)
    state.feed(packed(gps(), home(), global_position(), system=system, component=component), 1.)
    packet = state.snapshot(1., None)
    assert packet['gps'] is packet['home'] is packet['global_position'] is packet['motors'] is None
    assert packet['home_relative'] == dict(horizontal_distance_m=None, altitude_m=None,
        age_sec=None, valid=False, reason='home_unavailable')


@pytest.mark.parametrize('change', [dict(fix=0), dict(fix=2), dict(fix=9), dict(fix=255),
    dict(lat=2147483647), dict(lon=2147483647), dict(stamp=0)])
def test_no_fix_and_malformed_gps_cannot_validate_home_distance(change):
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), gps(**change), home(), global_position()), 1.)
    packet = state.snapshot(1., None)
    assert not packet['gps']['valid'] and not packet['global_position']['valid']
    assert not packet['home_relative']['valid']
    json.dumps(packet, allow_nan=False)


@pytest.mark.parametrize('change,reason', [
    ({}, 'ok'), (dict(fix=0, stamp=0), 'no_gps'), (dict(fix=1), 'no_fix'),
    (dict(fix=2), 'fix_2d'), (dict(fix=255), 'invalid_fix'),
    (dict(stamp=0), 'missing_timestamp'), (dict(lat=2147483647), 'invalid_coordinates'),
])
def test_gps_diagnostic_preserves_source_time_and_distinguishes_silence(change, reason):
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat()), 10.)
    assert state.snapshot(10., None)['gps'] is None
    state.feed(packed(gps(**change)), 10.)
    report = state.snapshot(10., None)['gps']
    assert report['reason'] == reason and report['valid'] is (reason == 'ok')
    assert report['source_time_usec'] == change.get('stamp', 1000)
    assert report['coordinates_in_range'] is ('lat' not in change)
    expired = state.snapshot(12.01, None)['gps']
    assert not expired['valid'] and expired['reason'] == 'stale'


def test_px4_zero_stamp_no_gps_revokes_fix_without_reopening_old_samples():
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), gps(1000000), home(), global_position()), 10.)
    assert state.snapshot(10., None)['home_relative']['valid']
    fault = packed(gps(0, fix=0, satellites=255, eph=65535, epv=65535))
    for now in (11.01, 11.5):
        assert len(state.feed(fault, now)) == 1
        packet = state.snapshot(now, None)
        assert packet['gps']['fix_type'] == 0 and not packet['gps']['valid']
        assert packet['gps']['satellites'] is packet['gps']['hdop'] is None
        assert not packet['home_relative']['valid']
        assert packet['observation_ids']['GPS_RAW_INT'] == [0, now]
        assert state.stamps['GPS_RAW_INT'] == 1000000  # Keep the high-water mark.
    for stamp in (0, 999999, 1000000):
        assert not state.feed(packed(gps(stamp)), 11.6)
        assert state.snapshot(11.6, None)['gps']['fix_type'] == 0
    assert not state.feed(packed(gps(2000000), system=2), 11.7)
    assert len(state.feed(packed(gps(2000000)), 11.8)) == 1
    assert state.snapshot(11.8, None)['gps']['valid']


def test_gps_sentinels_and_missing_accuracy_extensions_do_not_become_zero_accuracy():
    state = live.FCStatus(1, 1)
    state.feed(packed(gps(satellites=255, eph=65535, epv=65535, h_acc=0, v_acc=4294967295)), 1.)
    packet = state.snapshot(1., None)['gps']
    assert all(packet[key] is None for key in ('satellites', 'hdop', 'vdop',
        'horizontal_accuracy_m', 'vertical_accuracy_m'))


def test_invalid_estimator_overrides_raw_gps_and_abs_estimator_supports_gpsless_position():
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), gps(), home(), global_position(), estimator()), 1.)
    assert not state.snapshot(1., None)['home_relative']['valid']
    absolute = M.ESTIMATOR_POS_HORIZ_ABS | M.ESTIMATOR_POS_VERT_ABS
    state.feed(packed(estimator(2000, absolute)), 1.1)
    assert state.snapshot(1.1, None)['home_relative']['valid']
    state.feed(packed(estimator(3000, absolute | M.ESTIMATOR_GPS_GLITCH)), 1.2)
    assert not state.snapshot(1.2, None)['home_relative']['valid']
    gpsless = live.FCStatus(1, 1)
    gpsless.feed(packed(heartbeat(), home(), global_position(), estimator(1000, absolute)), 1.)
    assert gpsless.snapshot(1., None)['home_relative']['valid']


def test_home_and_global_invalid_coordinates_are_null_and_unusable():
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), gps(), home(latitude=2147483647),
        global_position(longitude=2147483647)), 1.)
    packet = state.snapshot(1., None)
    assert packet['home']['latitude_deg'] is None and not packet['home']['valid']
    assert packet['global_position']['longitude_deg'] is None
    assert not packet['home_relative']['valid']
    assert packet['home_relative']['horizontal_distance_m'] is None
    assert packet['tx_bytes'] == 0


def test_rf_home_and_global_display_are_forwarded_within_existing_bandwidth_budget():
    wire = bytearray()
    radio = SimpleNamespace(write=lambda payload: (wire.extend(payload), len(payload))[1])
    forwarder, sender = live.TelemetryForwarder(radio, 57600), live.FCStatus(1, 1)
    for index in range(100):
        stamp, now = (index+1)*1000, index*.01
        forwarder.forward(sender.feed(packed(heartbeat(), _gps_health(), gps(stamp),
            home(), global_position(stamp), odometry(stamp)), now), now)
    assert 0 < len(wire) <= 2048
    received = live.FCStatus(1, 1)
    received.feed(bytes(wire), 1.)
    packet = received.snapshot(1., None)
    assert packet['home_relative']['valid'] and packet['home_relative']['altitude_m'] == 10.
    assert packet['motors'] is None and packet['tx_bytes'] == 0
    messages = M.MAVLink(None).parse_buffer(bytes(wire))
    assert sum(message.get_type() == 'HOME_POSITION' for message in messages) == 1


def test_unavailable_home_never_falls_back_to_flight_relative_altitude_or_local_origin():
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), gps(), global_position(), odometry()), 1.)
    packet = state.snapshot(1., None)
    assert packet['global_position']['valid'] and packet['global_position']['relative_altitude_m'] == 999.
    assert packet['home_relative']['reason'] == 'home_unavailable'
    assert packet['home_relative']['altitude_m'] is None


def test_nonzero_home_timestamp_replay_does_not_replace_current_home():
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), gps(), home(stamp=2000), global_position()), 1.)
    state.feed(packed(home(altitude=0, stamp=1000)), 1.1)
    assert state.snapshot(1.1, None)['home_relative']['altitude_m'] == 10.
    state.feed(packed(home(altitude=0, stamp=0)), 1.2)
    assert state.snapshot(1.2, None)['home_relative']['altitude_m'] == 10.


def test_home_relative_age_includes_older_global_validity_evidence():
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), gps(), home()), 1.)
    state.feed(packed(global_position()), 2.)
    packet = state.snapshot(2., None)
    assert packet['global_position']['source_age_sec'] == 0.
    assert packet['global_position']['age_sec'] == 1.
    assert packet['home_relative']['age_sec'] == 1.
    assert packet['home_relative']['valid']
    state.feed(packed(heartbeat(), global_position(2000)), 3.1)
    assert not state.snapshot(3.1, None)['home_relative']['valid']


@pytest.mark.parametrize('stamp', [0, 1000])
def test_identical_static_home_can_retry_rf_without_refreshing_observation(stamp):
    state = live.FCStatus(1, 1)
    wire = packed(home(stamp=stamp))
    assert len(state.feed(wire, 1.)) == 1
    repeated = state.feed(wire, 2.1)
    assert len(repeated) == 1 and repeated[0].get_type() == 'HOME_POSITION'
    assert state.snapshot(2.1, None)['home']['age_sec'] == pytest.approx(1.1)
    # First send is lost; the repeated reference can still traverse RF later.
    received = live.FCStatus(1, 1)
    radio = SimpleNamespace(write=lambda payload: (received.feed(payload, 2.1), len(payload))[1])
    live.TelemetryForwarder(radio, 57600).forward(repeated, 2.1)
    assert received.snapshot(2.1, None)['home']['valid']
    if stamp:
        assert state.feed(packed(home(altitude=0, stamp=stamp)), 2.2) == []
        assert state.snapshot(2.2, None)['home']['altitude_msl_m'] == 50.


def test_type19_is_observed_without_flight_permission_and_units_are_explicit():
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), sys_status(), estimator(), odometry()), 10.)
    state.feed(packed(odometry(2000), M.MAVLink_attitude_message(
        2000, math.pi/2, 0., -math.pi, 0., 0., 0.)), 10.1)
    packet = state.snapshot(10.2, '/dev/ttyACM0')
    assert packet['connected'] and packet['firmware'] == 'MAV_AUTOPILOT_PX4'
    assert packet['mavtype'] == 'MAV_TYPE_VTOL_DUOROTOR' and packet['armed'] is False
    assert packet['tx_bytes'] == 0 and packet['rx_bytes'] > 0
    assert packet['mode'] is None
    assert packet['battery']['voltage_v'] == 12.
    assert packet['battery']['current_a'] == 1.25
    assert packet['attitude']['roll_deg'] == pytest.approx(90.)
    assert packet['position']['frame'] == 'LOCAL_NED'
    assert packet['position']['xyz_m'] == pytest.approx([1., 2., -3.])
    assert packet['position']['valid'] and packet['horizontal_valid']
    assert 'can_start' not in packet and 'flight_ready' not in packet
    json.dumps(packet, allow_nan=False)


def test_missing_and_sentinel_fields_remain_unknown():
    state = live.FCStatus(1, 1)
    empty = state.snapshot(0., None)
    assert not empty['connected'] and empty['heartbeat_age_sec'] is None
    assert empty['battery'] is empty['attitude'] is empty['position'] is None
    assert empty['horizontal_valid'] is None
    state.feed(packed(sys_status(65535, -1, -1), M.MAVLink_attitude_message(
        1, float('nan'), 0., 0., 0., 0., 0.)), 1.)
    packet = state.snapshot(1., None)
    assert {key: packet['battery'][key] for key in ('voltage_v', 'current_a', 'remaining_pct', 'age_sec')} == dict(
        voltage_v=None, current_a=None, remaining_pct=None, age_sec=0.)
    assert packet['battery']['raw_fields'] == dict(voltage_battery=65535, current_battery=-1, battery_remaining=-1)
    assert packet['attitude']['roll_deg'] is None
    json.dumps(packet, allow_nan=False)


@pytest.mark.parametrize('system,component', [(2, 1), (1, 2)])
def test_wrong_source_packets_never_become_status(system, component):
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), sys_status(), odometry(), system=system, component=component), 1.)
    packet = state.snapshot(1., None)
    assert not packet['connected'] and packet['position'] is packet['battery'] is None
    assert packet['rx_bytes'] > 0 and packet['tx_bytes'] == 0


def test_each_message_ages_independently_and_replays_cannot_refresh_position():
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), estimator(), odometry()), 1.)
    state.feed(packed(odometry(2000)), 1.1)
    assert state.snapshot(1.2, None)['position']['valid']
    state.feed(packed(heartbeat(), odometry(2000)), 2.)
    packet = state.snapshot(2., None)
    assert packet['connected'] and not packet['position']['valid']
    assert packet['position']['age_sec'] == pytest.approx(.9)
    packet = state.snapshot(4.1, None)
    assert not packet['connected'] and not packet['horizontal_valid']


def test_attitude_source_boot_stamp_identifies_repackaged_sample_without_refreshing_it():
    state = live.FCStatus(1, 1)
    state.feed(packed(M.MAVLink_attitude_message(1000, .1, .2, .3, 0., 0., 0.)), 1.)
    first, repeated = (state.snapshot(now, None)['attitude'] for now in (1.25, 1.75))
    assert first['source_time_boot_ms'] == repeated['source_time_boot_ms'] == 1000
    assert first['age_sec'] == .25 and repeated['age_sec'] == .75
    state.feed(packed(M.MAVLink_attitude_message(1200, .1, .2, .3, 0., 0., 0.)), 2.)
    assert state.snapshot(2., None)['attitude']['source_time_boot_ms'] == 1200


@pytest.mark.parametrize('change', [dict(reset=1), dict(stamp=500), dict(frame=4), dict(x=float('nan'))])
def test_reset_wrong_frame_and_nonfinite_position_never_valid(change):
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), estimator(), odometry()), 1.)
    values = dict(stamp=2000)
    values.update(change)
    state.feed(packed(odometry(**values)), 1.1)
    packet = state.snapshot(1.1, None)
    assert not packet['position']['valid']
    assert packet['reset_changed'] == ('reset' in change or change.get('stamp', 2000) < 1000)
    json.dumps(packet, allow_nan=False)


def test_primary_battery_cells_and_unknown_values():
    state = live.FCStatus(1, 1)
    message = M.MAVLink_battery_status_message(0, 0, 0, 32767,
        [4000, 4100, 4200] + [65535]*7, -1, -1, -1, -1)
    state.feed(packed(message), 1.)
    assert state.snapshot(1., None)['battery']['voltage_v'] == pytest.approx(12.3)
    message.voltages = [65535]*10
    state.feed(packed(message), 2.)
    assert state.snapshot(2., None)['battery']['voltage_v'] is None


def test_primary_battery_warning_has_its_own_age_and_never_comes_from_pack_one():
    state = live.FCStatus(1, 1)
    pack = M.MAVLink_battery_status_message(0, 0, 0, 32767, [65535]*10, -1, -1, -1, -1,
        charge_state=M.MAV_BATTERY_CHARGE_STATE_FAILED, fault_bitmask=M.MAV_BATTERY_FAULT_CELL_FAIL)
    state.feed(packed(pack), 10.)
    state.feed(packed(sys_status()), 11.)
    pack.id, pack.charge_state, pack.fault_bitmask = 1, M.MAV_BATTERY_CHARGE_STATE_OK, 0
    state.feed(packed(pack), 12.)
    packet = state.snapshot(12.25, None)
    assert packet['battery']['source_message'] == 'SYS_STATUS'
    assert packet['battery_status'] == dict(age_sec=2.25, charge_state=5, fault_bitmask=4)
    pack.id = 0
    state.feed(packed(pack), 13.)
    assert state.snapshot(13., None)['battery_status'] == dict(age_sec=0., charge_state=1, fault_bitmask=0)


@pytest.mark.parametrize('pack_first', [False, True])
def test_battery_same_receipt_prefers_measurements_but_newer_empty_report_wins(pack_first):
    state = live.FCStatus(1, 1)
    empty = sys_status(65535, -1, -1)
    pack = M.MAVLink_battery_status_message(0, 0, 0, 32767,
        [12300] + [65535]*9, 125, -1, -1, 77)
    state.feed(packed(pack, empty) if pack_first else packed(empty, pack), 10.)
    report = state.snapshot(10.25, None)['battery']
    assert report['source_message'] == 'BATTERY_STATUS' and report['source_message_id'] == 147
    assert report['battery_id'] == 0 and report['age_sec'] == .25
    assert (report['voltage_v'], report['current_a'], report['remaining_pct']) == (12.3, 1.25, 77)
    state.feed(packed(empty), 11.)
    newest = state.snapshot(11., None)['battery']
    assert newest['source_message'] == 'SYS_STATUS' and newest['battery_id'] is None
    assert newest['voltage_v'] is newest['current_a'] is newest['remaining_pct'] is None


def test_battery_same_receipt_keeps_partial_sys_status_without_mixing():
    state = live.FCStatus(1, 1)
    pack = M.MAVLink_battery_status_message(0, 0, 0, 32767, [65535]*10, 125, -1, -1, 77)
    state.feed(packed(sys_status(0, -1, -1), pack), 10.)
    report = state.snapshot(10., None)['battery']
    assert report['source_message'] == 'SYS_STATUS' and report['voltage_v'] == 0.
    assert report['current_a'] is report['remaining_pct'] is None


def test_battery_provenance_uses_one_actual_message_without_filling_from_older_fields():
    state = live.FCStatus(7, 3)
    state.feed(packed(sys_status(12400, -1, 75), system=7, component=3), 1.)
    first = state.snapshot(1.25, None)['battery']
    assert first['source_message'] == 'SYS_STATUS' and first['source_message_id'] == 1
    assert first['source_system_id'] == 7 and first['source_component_id'] == 3
    assert first['battery_id'] is None and first['age_sec'] == .25
    assert first['raw_fields'] == dict(voltage_battery=12400, current_battery=-1, battery_remaining=75)
    # A disabled/absent battery health bit is not permission to invent or discard FC values.
    assert first['voltage_v'] == 12.4 and first['current_a'] is None
    message = M.MAVLink_battery_status_message(0, 0, 0, 32767, [65535]*10, 125, -1, -1, -1)
    state.feed(packed(message, system=7, component=3), 2.)
    second = state.snapshot(2.5, None)['battery']
    assert second['source_message'] == 'BATTERY_STATUS' and second['source_message_id'] == 147
    assert second['battery_id'] == 0 and second['age_sec'] == .5
    assert second['voltage_v'] is None and second['current_a'] == 1.25
    assert second['remaining_pct'] is None  # Do not carry SYS_STATUS's older 75% forward.
    assert second['raw_fields'] == dict(voltages=[65535]*10, voltages_ext=[0]*4,
                                      current_battery=125, battery_remaining=-1)
    # Another pack must never replace the selected primary battery.
    message.id = 1
    state.feed(packed(message, system=7, component=3), 3.)
    assert state.snapshot(3., None)['battery']['age_sec'] == 1.
    json.dumps(second, allow_nan=False)


@pytest.mark.parametrize('current,expected', [(-1, None), (-2, -.02), (0, 0.), (125, 1.25)])
def test_battery_current_keeps_signed_fc_report_but_minus_one_is_unknown(current, expected):
    state = live.FCStatus(1, 1)
    state.feed(packed(sys_status(0, current, 101)), 1.)
    battery = state.snapshot(1., None)['battery']
    assert battery['current_a'] == expected
    assert battery['raw_fields']['current_battery'] == current
    assert battery['voltage_v'] == 0. and battery['remaining_pct'] is None


@pytest.mark.parametrize('base,extension,expected', [
    ([12000]+[65535]*9, [4000, 0, 0, 0], 12.),
    ([65535]*10, [4000, 0, 0, 0], None),
    ([4000]*10, [4100, 0, 65535, 0], 44.1),
])
def test_battery_extension_cells_require_ten_valid_base_cells(base, extension, expected):
    state = live.FCStatus(1, 1)
    message = M.MAVLink_battery_status_message(0, 0, 0, 32767, base, -1, -1, -1, -1,
                                              voltages_ext=extension)
    state.feed(packed(message), 1.)
    battery = state.snapshot(1., None)['battery']
    assert battery['voltage_v'] == expected
    assert battery['raw_fields']['voltages_ext'] == extension


@pytest.mark.parametrize('mode', ['delayed', 'nonce_only', 'silent', 'error_after_hb'])
def test_rf_query_suppresses_initial_empty_updates_but_keeps_final_unknown_or_error(monkeypatch, mode):
    now, reports, closed = [0.], [], []
    marker = packed(M.MAVLink_ping_message(123, 0, 250, 196), system=251, component=196)
    class Radio:
        def __enter__(self): return self
        def __exit__(self, *unused): closed.append(True)
        def reset_input_buffer(self): pass
        def write(self, payload):
            assert M.MAVLink(None).parse_buffer(payload)[0].get_type() == 'PING'
            return len(payload)
        def read(self, size):
            now[0] += .25
            if mode == 'error_after_hb' and now[0] >= 1.5:
                raise OSError('local_read_failed')
            if mode == 'silent' or now[0] < .75:
                return b''
            return marker + (packed(heartbeat(), sys_status())
                if mode != 'nonce_only' and now[0] >= 1.25 else b'')
    monkeypatch.setattr(live.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(live.secrets, 'randbits', lambda size: 123)
    monkeypatch.setattr(live.preflight, 'port_readiness', lambda *a: ('pass', '', {}))
    monkeypatch.setattr(live.preflight, 'open_radio', lambda *a: Radio())
    monkeypatch.setattr(live.subprocess, 'Popen', lambda *a, **k: pytest.fail('SSH started'))
    monkeypatch.setattr(live, 'emit', lambda packet: reports.append((now[0], packet)))
    args = SimpleNamespace(telemetry_device=live.preflight.DEFAULT_DEVICE,
        telemetry_baud=57600, execution_config=None)
    assert live.run_telemetry(args) == (1 if mode == 'error_after_hb' else 0)
    assert closed and reports
    expected_ping_id = None if mode == 'silent' else 1.25 if mode == 'error_after_hb' else 3.
    assert reports[-1][1]['radio_observation_id'] == expected_ping_id
    if mode in ('nonce_only', 'silent'):
        assert len(reports) == 1 and reports[0][0] == 3.
        assert reports[0][1]['fc_port_state'] == 'unknown'
        assert not reports[0][1]['connected']
    else:
        assert reports[0][0] >= 1.25
        assert all(p['radio_session_confirmed'] and p['connected'] for _, p in reports[:-1])
    if mode == 'error_after_hb':
        assert reports[-1][1]['fc_port_state'] == 'fail'
        assert 'RF 상태 조회 실패' in reports[-1][1]['detail']


def test_busy_fc_is_skip_and_never_opens_either_serial_port(monkeypatch, capsys):
    monkeypatch.setattr(live.preflight, 'fc_port_readiness',
        lambda device: ('skip', 'busy', dict(device='/dev/ttyACM0')))
    monkeypatch.setattr(live.preflight, 'open_fc_readonly', lambda *a: pytest.fail('busy FC opened'))
    monkeypatch.setattr(live.preflight, 'open_radio', lambda *a: pytest.fail('radio opened'))
    assert live.remote(dict(device=None, baud=115200, system_id=1, component_id=1)) == 0
    packet = json.loads(capsys.readouterr().out)
    assert packet['fc_port_state'] == 'skip' and packet['tx_bytes'] == 0


@pytest.mark.parametrize('state', ['fail', 'skip'])
def test_remote_usb_result_proves_ssh_without_claiming_fc_data(monkeypatch, capsys, state):
    monkeypatch.setattr(live.preflight, 'fc_port_readiness',
        lambda device: (state, 'FC unavailable', {}))
    assert live.remote(dict(device=None, baud=115200, system_id=1, component_id=1)) == 0
    packet = json.loads(capsys.readouterr().out)
    assert packet['ssh_state'] == 'pass'
    assert packet['fc_port_state'] == state and not packet['connected']


def test_remote_fc_open_failure_is_handled_protocol_response(monkeypatch, capsys):
    monkeypatch.setattr(live.preflight, 'fc_port_readiness',
        lambda device: ('pass', 'ready', dict(device='/dev/ttyACM0')))
    def fail(*args):
        raise OSError('port unavailable')
    monkeypatch.setattr(live.preflight, 'open_fc_readonly', fail)
    assert live.remote(dict(device=None, baud=115200, system_id=1, component_id=1)) == 0
    packet = json.loads(capsys.readouterr().out)
    assert packet['ssh_state'] == 'pass' and packet['fc_port_state'] == 'fail'
    assert packet['device'] == '/dev/ttyACM0' and packet['tx_bytes'] == 0


def test_bounded_probe_streams_and_closes_port_before_return(monkeypatch, capsys):
    now = [0.]
    monkeypatch.setattr(live.time, 'monotonic', lambda: now[0])
    class Port:
        closed = False
        def __enter__(self): return self
        def __exit__(self, *unused): self.closed = True
        def read(self, size):
            now[0] += .05
            return packed(heartbeat())
        def write(self, value): pytest.fail('FC transmitted')
    port = Port()
    monkeypatch.setattr(live.preflight, 'fc_port_readiness',
        lambda device: ('pass', 'ready', dict(device='/dev/ttyACM0')))
    monkeypatch.setattr(live.preflight, 'open_fc_readonly', lambda *a: port)
    assert live.remote(dict(device=None, baud=115200, system_id=1, component_id=1)) == 0
    packets = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert port.closed and 3. <= now[0] < 3.1
    assert 6 <= len(packets) <= 8
    assert all(packet['tx_bytes'] == 0 for packet in packets)
    assert packets[-1]['connected']


def test_interrupted_probe_closes_fc(monkeypatch):
    class Port:
        closed = False
        def __enter__(self): return self
        def __exit__(self, *unused): self.closed = True
        def read(self, size): raise KeyboardInterrupt()
    port = Port()
    monkeypatch.setattr(live.preflight, 'fc_port_readiness', lambda device: ('pass', '', dict(device='/dev/ttyACM0')))
    monkeypatch.setattr(live.preflight, 'open_fc_readonly', lambda *a: port)
    with pytest.raises(KeyboardInterrupt):
        live.remote(dict(device=None, baud=115200, system_id=1, component_id=1))
    assert port.closed


@pytest.mark.parametrize('settings', [dict(device='/tmp/fc', baud=115200, system_id=1, component_id=1),
    dict(device=None, baud=True, system_id=1, component_id=1),
    dict(device=None, baud=115200, system_id=0, component_id=1),
    dict(device=None, baud=115200, system_id=1, component_id=1, extra=True)])
def test_remote_settings_rejected_before_port_check(settings, monkeypatch):
    monkeypatch.setattr(live.preflight, 'fc_port_readiness', lambda *a: pytest.fail('invalid device checked'))
    with pytest.raises(ValueError):
        live.remote(settings)


def test_execution_config_selects_only_readonly_fc_settings(tmp_path):
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(dict(fc=dict(device='/dev/ttyACM1', baud=57600,
        system_id=2, component_id=3, sender_system=252, sender_component=196))))
    assert live.fc_settings(str(path)) == dict(device='/dev/ttyACM1', baud=57600, system_id=2, component_id=3)


def test_bootstrap_and_ssh_are_memory_only_and_do_not_open_radio(monkeypatch):
    args = SimpleNamespace(pi_host='balloon-pi', telemetry_device=live.preflight.DEFAULT_DEVICE,
                           telemetry_baud=57600, execution_config=None)
    monkeypatch.setattr(live.preflight, 'open_radio', lambda *a: pytest.fail('radio opened'))
    calls = []
    class Process:
        pid = 999999
        stdin = SimpleNamespace(write=lambda text: calls.append(text), close=lambda: None)
        def wait(self, timeout): return 0
        def poll(self): return 0
    def popen(argv, **kwargs):
        calls.append((argv, kwargs))
        return Process()
    monkeypatch.setattr(live.subprocess, 'Popen', popen)
    assert live.run_ssh(args) == 0
    argv, kwargs = calls[0]
    assert 'StrictHostKeyChecking=yes' in argv and '--remote-status' in argv[-1]
    assert kwargs['stdout'] is None
    assert 'M.MAVLink(None)' in calls[1]
    assert 'station_execution' not in inspect.getsource(live)


def test_same_timestamp_reset_change_still_invalidates_position():
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), estimator(), odometry()), 1.)
    state.feed(packed(odometry(2000)), 1.1)
    state.feed(packed(odometry(2000, reset=1)), 1.2)
    packet = state.snapshot(1.2, None)
    assert packet['reset_changed'] and not packet['position']['valid']


def test_missing_codec_is_reported_without_retrying_the_failed_import(monkeypatch, capsys):
    import builtins
    original = builtins.__import__
    def missing(name, *args, **kwargs):
        if name.startswith('pymavlink'):
            raise ImportError('unavailable')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', missing)
    assert live.main(['--remote-status']) == 0
    packet = json.loads(capsys.readouterr().out)
    assert packet['fc_port_state'] == 'fail' and packet['tx_bytes'] == 0
    assert packet['ssh_state'] == 'pass'
    assert not packet['connected']


def test_local_position_without_valid_estimator_is_displayed_but_invalid():
    state = live.FCStatus(1, 1)
    for stamp in (1, 2):
        state.feed(packed(M.MAVLink_local_position_ned_message(stamp, 1., 2., 3., 0., 0., 0.)), stamp*.1)
    packet = state.snapshot(.2, None)
    assert packet['position']['xyz_m'] == [1., 2., 3.]
    assert packet['position']['valid'] is False and packet['position']['reset_counter'] is None
    state.feed(packed(estimator()), .2)
    assert state.snapshot(.2, None)['position']['valid'] is True


def test_mode_and_armed_are_decoded_without_commanding_a_change():
    message = heartbeat()
    message.base_mode = (M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED | M.MAV_MODE_FLAG_MANUAL_INPUT_ENABLED
                         | M.MAV_MODE_FLAG_SAFETY_ARMED)
    message.custom_mode = 2 << 16
    state = live.FCStatus(1, 1)
    state.feed(packed(message), 1.)
    packet = state.snapshot(1., None)
    assert packet['mode'] == 'ALTCTL' and packet['armed'] is True
    assert packet['tx_bytes'] == 0


def test_rf_receiver_requires_this_session_marker_and_fc_source():
    receiver = live.TelemetryReceiver(dict(device=None, baud=115200, system_id=1, component_id=1), 123)
    receiver.feed(packed(heartbeat()), 10.)
    assert not receiver.status.snapshot(10., None)['connected']
    marker = M.MAVLink_ping_message(122, 0, 250, 196)
    receiver.feed(packed(marker, system=251, component=196), 10.1)
    receiver.feed(packed(heartbeat()), 10.1)
    assert not receiver.session_confirmed
    marker.time_usec = 123
    wire = packed(marker, system=251, component=196)
    receiver.feed(wire[:5], 10.2)
    receiver.feed(wire[5:], 10.2)
    receiver.feed(packed(heartbeat(), system=2), 10.3)
    assert not receiver.status.snapshot(10.3, None)['connected']
    receiver.feed(packed(heartbeat(), estimator(), odometry()), 10.4)
    receiver.feed(packed(odometry(2000)), 10.5)
    packet = receiver.status.snapshot(10.5, None)
    assert receiver.session_confirmed and receiver.fc_messages == 4
    assert packet['connected'] and packet['position']['valid']
    assert receiver.rx_bytes > packet['rx_bytes'] > 0 and packet['tx_bytes'] == 0
    receiver.feed(packed(odometry(2000)), 11.)
    assert not receiver.status.snapshot(11., None)['position']['valid']


def test_rf_forwarder_preserves_only_allowed_fc_frames_and_bounds_bandwidth():
    class Radio:
        def __init__(self): self.payloads = []
        def write(self, payload): self.payloads.append(bytes(payload)); return len(payload)
    radio = Radio()
    forwarder = live.TelemetryForwarder(radio, 57600)
    state = live.FCStatus(1, 1)
    forbidden = M.MAVLink_command_long_message(1, 1, M.MAV_CMD_COMPONENT_ARM_DISARM,
        0, 1., 0., 0., 0., 0., 0., 0.)
    for index in range(100):
        now = index*.01
        messages = state.feed(packed(heartbeat(), estimator(index+1), odometry(index+1), forbidden), now)
        forwarder.forward(messages, now)
    wire = b''.join(radio.payloads)
    parsed = M.MAVLink(None).parse_buffer(wire)
    counts = {kind: sum(m.get_type() == kind for m in parsed) for kind in live.RF_RATES}
    assert 0 < len(wire) <= 2048
    assert 0 < counts['HEARTBEAT'] <= 2 and 0 < counts['ODOMETRY'] <= 5
    assert all(m.get_type() in live.RF_RATES and m.get_srcSystem() == 1 for m in parsed)
    assert forwarder.tx_bytes == len(wire)


def test_rf_bad_crc_and_wrong_marker_do_not_prove_connection():
    receiver = live.TelemetryReceiver(dict(device=None, baud=115200, system_id=1, component_id=1), 123)
    marker = M.MAVLink_ping_message(123, 0, 250, 196)
    receiver.feed(packed(marker, system=1), 0.)
    damaged = bytearray(packed(heartbeat()))
    damaged[-1] ^= 1
    receiver.feed(bytes(damaged), .1)
    assert not receiver.session_confirmed and not receiver.fc_messages


@pytest.mark.parametrize('change', [dict(frame=4), dict(x=float('nan'))])
def test_unusable_odometry_does_not_suppress_valid_local_position(change):
    wire = bytearray()
    radio = SimpleNamespace(write=lambda payload: (wire.extend(payload), len(payload))[1])
    sender = live.FCStatus(1, 1)
    forwarder = live.TelemetryForwarder(radio, 57600)
    for stamp, now in ((1000, 1.), (2000, 1.21)):
        local = M.MAVLink_local_position_ned_message(stamp, 1., 2., 3., .1, .2, .3)
        forwarder.forward(sender.feed(packed(heartbeat(), estimator(stamp), odometry(stamp, **change), local), now), now)
    parsed = M.MAVLink(None).parse_buffer(bytes(wire))
    assert all(message.get_type() != 'ODOMETRY' for message in parsed)
    received = live.FCStatus(1, 1)
    received.feed(bytes(wire), 2.)
    assert received.snapshot(2., None)['position']['valid']
    assert received.snapshot(2., None)['position']['xyz_m'] == [1., 2., 3.]


@pytest.mark.parametrize('drop_first_marker', [False, True])
def test_remote_rf_uses_only_radio_writes_and_reports_closed_after_both_ports(monkeypatch, drop_first_marker):
    now, packets = [0.], []
    marker_times, writes = [], []
    receiver = live.TelemetryReceiver(dict(system_id=1, component_id=1), 123)
    monkeypatch.setattr(live.time, 'monotonic', lambda: now[0])
    class Port:
        def __init__(self, role): self.role, self.closed = role, False
        def __enter__(self): return self
        def __exit__(self, *unused): self.closed = True
        def read(self, size):
            assert self.role == 'fc'
            now[0] += .05
            return packed(heartbeat(), sys_status())
        def write(self, value):
            assert self.role == 'radio', 'FC write attempted'
            value = bytes(value)
            writes.append((now[0], len(value)))
            message = M.MAVLink(None).parse_buffer(value)[0]
            if message.get_type() == 'PING':
                marker_times.append(now[0])
                assert live.preflight.ping_matches(message, 123, 0)
                if drop_first_marker and len(marker_times) == 1:
                    return len(value)
            receiver.feed(value, now[0])
            return len(value)
    fc, radio = Port('fc'), Port('radio')
    def emit(packet):
        if packet['state'] == 'closed': assert fc.closed and radio.closed
        packets.append(packet)
    monkeypatch.setattr(live, 'emit', emit)
    monkeypatch.setattr(live.preflight, 'fc_port_readiness', lambda device: ('pass', '', dict(device='/dev/ttyACM0')))
    monkeypatch.setattr(live.preflight, 'port_readiness', lambda device: ('pass', '', {}))
    monkeypatch.setattr(live.preflight, 'open_fc_readonly', lambda *a: fc)
    monkeypatch.setattr(live.preflight, 'open_radio', lambda *a: radio)
    assert live.remote_telemetry(dict(device=None, baud=115200, system_id=1, component_id=1),
        live.preflight.DEFAULT_DEVICE, 57600, 123) == 0
    assert fc.closed and radio.closed and 3. <= now[0] < 3.1
    assert [packet['state'] for packet in packets] == ['ready', 'closed']
    assert all('connected' not in packet and 'battery' not in packet for packet in packets)
    assert receiver.session_confirmed and receiver.status.snapshot(now[0], None)['connected']
    assert 5 <= len(marker_times) <= 6 and marker_times[0] == 0.
    assert all(.5 <= b-a < .56 for a, b in zip(marker_times, marker_times[1:]))
    assert marker_times[-1] < 3.
    window_start, window_bytes = None, 0
    for stamp, size in writes:
        if window_start is None or stamp-window_start >= 1.:
            window_start, window_bytes = stamp, 0
        window_bytes += size
        assert window_bytes <= 2048  # Includes every marker retry.
    assert packets[-1]['radio_tx_bytes'] == sum(size for _, size in writes)


def test_repeated_rf_marker_does_not_refresh_or_replay_fc_observations():
    receiver = live.TelemetryReceiver(dict(system_id=1, component_id=1), 123)
    marker = packed(M.MAVLink_ping_message(123, 0, 250, 196), system=251, component=196)
    receiver.feed(marker+packed(heartbeat(), estimator(), odometry()), 10.)
    receiver.feed(packed(odometry(2000)), 10.1)
    assert receiver.status.snapshot(10.1, None)['position']['valid']
    receiver.feed(marker+packed(odometry(2000)), 10.6)
    packet = receiver.status.snapshot(10.6, None)
    assert not packet['position']['valid']
    assert packet['position']['age_sec'] == pytest.approx(.5)
    assert packet['heartbeat_age_sec'] == pytest.approx(.6)
    receiver.feed(marker, 12.1)
    assert not receiver.status.snapshot(12.1, None)['connected']


def test_remote_rf_busy_fc_never_opens_or_writes_any_port(monkeypatch, capsys):
    monkeypatch.setattr(live.preflight, 'fc_port_readiness', lambda device: ('skip', 'busy', {}))
    monkeypatch.setattr(live.preflight, 'open_fc_readonly', lambda *a: pytest.fail('FC opened'))
    monkeypatch.setattr(live.preflight, 'open_radio', lambda *a: pytest.fail('RF opened'))
    assert live.remote_telemetry(dict(device=None, baud=115200, system_id=1, component_id=1),
        live.preflight.DEFAULT_DEVICE, 57600, 123) == 0
    packet = json.loads(capsys.readouterr().out)
    assert packet['event'] == 'rf_bridge' and packet['state'] == 'skip'
    assert 'connected' not in packet and 'position' not in packet


def test_local_rf_busy_never_starts_ssh(monkeypatch, capsys):
    args = SimpleNamespace(pi_host='balloon-pi', telemetry_device=live.preflight.DEFAULT_DEVICE,
        telemetry_baud=57600, execution_config=None, transport='telemetry',
        pi_telemetry_device=None, pi_telemetry_baud=None)
    monkeypatch.setattr(live.preflight, 'port_readiness', lambda *a: ('skip', 'RF busy', {}))
    monkeypatch.setattr(live.subprocess, 'Popen', lambda *a, **k: pytest.fail('SSH started'))
    assert live.run(args) == 0
    packet = json.loads(capsys.readouterr().out)
    assert packet['transport'] == 'telemetry' and packet['radio_rx_bytes'] == 0
    assert packet['ssh_state'] == 'disabled' and not packet['connected']


@pytest.mark.parametrize('receive', [False, True])
def test_local_rf_status_uses_radio_bytes_not_ssh_values_and_closes_before_return(monkeypatch, capsys, receive):
    now, closed, stopped = [0.], [], []
    monkeypatch.setattr(live.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(live.secrets, 'randbits', lambda size: 123)
    marker = packed(M.MAVLink_ping_message(123, 0, 250, 196), system=251, component=196)
    class Radio:
        def __enter__(self): return self
        def __exit__(self, *unused): closed.append(True)
        def reset_input_buffer(self): pass
        def write(self, payload): pytest.fail('local radio transmitted')
        def read(self, size):
            now[0] += .05
            return marker+packed(heartbeat(), sys_status()) if receive else b''
    process = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(), wait=lambda timeout: 0)
    finish = dict(event='rf_bridge', state='closed', radio_tx_bytes=123, budget_dropped_messages=0)
    # Even forged measurement fields in SSH startup metadata cannot populate FC status.
    ready = dict(event='rf_bridge', state='ready', device='/dev/ttyACM0', connected=True,
                 battery=dict(voltage_v=99), position=dict(xyz_m=[999,999,999]))
    monkeypatch.setattr(live, 'bridge_reply', lambda proc: (ready, json.dumps(finish).encode()+b'\n'))
    monkeypatch.setattr(live.preflight, 'port_readiness', lambda *a: ('pass', '', {}))
    monkeypatch.setattr(live.preflight, 'open_radio', lambda *a: Radio())
    monkeypatch.setattr(live.subprocess, 'Popen', lambda *a, **k: process)
    monkeypatch.setattr(live.preflight, 'stop_process', lambda proc: stopped.append(proc))
    args = SimpleNamespace(pi_host='balloon-pi', telemetry_device=live.preflight.DEFAULT_DEVICE,
        telemetry_baud=57600, execution_config=None, transport='telemetry')
    assert live.run_telemetry_ssh(args) == 0
    packet = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert packet['transport'] == 'telemetry' and packet['ssh_state'] == 'pass'
    assert packet['connected'] is receive and packet['radio_session_confirmed'] is receive
    assert (packet['radio_rx_bytes'] > 0) is receive
    assert packet['tx_bytes'] == packet['radio_tx_bytes'] == 0
    assert packet['position'] is None
    assert packet['battery']['voltage_v'] == 12. if receive else packet['battery'] is None
    assert packet['remote_bridge_state'] == 'closed' and packet['remote_radio_tx_bytes'] == 123
    assert closed and stopped == [process] and process.stdin.closed and process.stdout.closed


def test_pi_off_failure_is_rf_failure_without_ssh_measurement_fallback(monkeypatch, capsys):
    closed, calls = [], []
    class Radio:
        def __enter__(self): return self
        def __exit__(self, *unused): closed.append(True)
        def reset_input_buffer(self): pass
    process = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO())
    monkeypatch.setattr(live.preflight, 'port_readiness', lambda *a: ('pass', '', {}))
    monkeypatch.setattr(live.preflight, 'open_radio', lambda *a: Radio())
    monkeypatch.setattr(live.subprocess, 'Popen', lambda argv, **k: (calls.append(argv), process)[1])
    monkeypatch.setattr(live, 'bridge_reply', lambda proc: (_ for _ in ()).throw(TimeoutError('Pi off')))
    monkeypatch.setattr(live.preflight, 'stop_process', lambda proc: None)
    args = SimpleNamespace(pi_host='balloon-pi', telemetry_device=live.preflight.DEFAULT_DEVICE,
        telemetry_baud=57600, execution_config=None, transport='telemetry')
    assert live.run_telemetry_ssh(args) == 1
    packet = json.loads(capsys.readouterr().out)
    assert packet['transport'] == 'telemetry' and packet['remote_bridge_state'] == 'fail'
    assert packet['ssh_state'] == 'fail' and not packet['connected'] and packet['radio_rx_bytes'] == 0
    assert len(calls) == 1 and '--remote-telemetry' in calls[0][-1]
    assert closed and process.stdin.closed and process.stdout.closed


def test_bridge_ready_preserves_coalesced_closed_reply():
    read, write = os.pipe()
    ready = dict(event='rf_bridge', state='ready')
    closed = json.dumps(dict(event='rf_bridge', state='closed')).encode()+b'\n'
    try:
        os.write(write, json.dumps(ready).encode()+b'\n'+closed)
        with os.fdopen(read, 'rb') as output:
            process = SimpleNamespace(stdout=output, poll=lambda: None)
            assert live.bridge_reply(process) == (ready, closed)
    finally:
        os.close(write)


def test_remote_radio_uses_execution_config_not_laptop_enumeration(tmp_path):
    path = tmp_path/'config.json'
    path.write_text(json.dumps(dict(radio=dict(device='/dev/ttyUSB9', baud=115200))))
    args = SimpleNamespace(pi_host='balloon-pi', execution_config=str(path),
        telemetry_device='/dev/ttyUSB1', telemetry_baud=57600,
        pi_telemetry_device='/dev/ttyUSB2', pi_telemetry_baud=9600)
    assert live.remote_radio_settings(args) == dict(device='/dev/ttyUSB9', baud=115200)


def test_ssh_timeout_reaps_the_helper(monkeypatch):
    args = SimpleNamespace(pi_host='balloon-pi', telemetry_device=live.preflight.DEFAULT_DEVICE,
                           telemetry_baud=57600, execution_config=None)
    closed, stopped = [], []
    process = SimpleNamespace(stdin=SimpleNamespace(write=lambda text: None,
        close=lambda: closed.append(True)), wait=lambda timeout: (_ for _ in ()).throw(
            subprocess.TimeoutExpired('fake-ssh', timeout)))
    monkeypatch.setattr(live.subprocess, 'Popen', lambda *a, **k: process)
    monkeypatch.setattr(live.preflight, 'stop_process', lambda proc: stopped.append(proc))
    with pytest.raises(subprocess.TimeoutExpired):
        live.run_ssh(args)
    assert stopped == [process] and closed


def test_bootstrap_rejects_invalid_remote_settings_without_installed_package():
    env = {key: value for key, value in os.environ.items() if key != 'PYTHONPATH'}
    result = subprocess.run([sys.executable, '-', '--remote-status', '--fc-settings', '{}'],
        input=live.bootstrap(), text=True, capture_output=True, env=env, cwd='/tmp', timeout=5.)
    assert result.returncode == 1
    packet = json.loads(result.stdout)
    assert packet['fc_port_state'] == 'fail' and packet['tx_bytes'] == 0
    assert 'ModuleNotFoundError' not in result.stderr


@pytest.mark.parametrize('terminate', [False, True])
def test_pty_receiver_never_transmits_and_releases_exclusive_port(terminate):
    import serial
    master, slave = os.openpty()
    path = os.ttyname(slave)
    script = '''
import sys
from balloon_locator import station_live_status as live
live.preflight.fc_port_readiness = lambda device: ('pass', '', {'device': sys.argv[1]})
raise SystemExit(live.main(['--remote-status']))
'''
    process = subprocess.Popen([sys.executable, '-c', script, path], stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    try:
        assert select.select([process.stdout], [], [], 3.)[0]
        first = json.loads(process.stdout.readline())
        assert first['fc_port_state'] == 'pass'
        with pytest.raises(serial.SerialException):
            serial.Serial(path, exclusive=True)
        os.write(master, packed(heartbeat(), sys_status()))
        if terminate:
            process.send_signal(signal.SIGTERM)
        output, error = process.communicate(timeout=5.)
        assert process.returncode == (130 if terminate else 0), error.decode()
        assert not select.select([master], [], [], .05)[0], 'receiver wrote bytes to FC'
        if not terminate:
            assert any(json.loads(line)['connected'] for line in output.splitlines())
        with serial.Serial(path, exclusive=True):
            pass  # The helper must release the port before its exit is visible.
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate()
        os.close(slave)
        os.close(master)


def test_pty_local_watch_retains_rf_after_three_seconds_and_term_releases_port():
    import serial
    master, slave = os.openpty()
    path = os.ttyname(slave)
    script = '''
import sys
from balloon_locator import station_live_status as live
open_radio = live.preflight.open_radio
live.preflight.port_readiness = lambda device: ('pass', '', {})
live.preflight.open_radio = lambda device, baud: open_radio(sys.argv[1], baud)
raise SystemExit(live.main(['--watch']))
'''
    process = subprocess.Popen([sys.executable, '-c', script, path], stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    try:
        assert select.select([process.stdout], [], [], 3.)[0]
        first = json.loads(process.stdout.readline())
        assert first['event'] == 'fc_status' and not first['connected']
        with pytest.raises(serial.SerialException):
            serial.Serial(path, exclusive=True)
        parser, messages = M.MAVLink(None), []
        started = live.time.monotonic()
        while live.time.monotonic()-started < 3.3:
            assert process.poll() is None, 'watch exited at the old bounded query timeout'
            if select.select([master], [], [], .1)[0]:
                for message in parser.parse_buffer(os.read(master, 4096)) or ():
                    messages.append(message)
                    assert message.get_type() == 'PING'
                    assert (message.target_system, message.target_component) == (251, 196)
                    os.write(master, packed(M.MAVLink_ping_message(message.time_usec,
                        message.seq, 250, 196), system=251, component=196)
                        + packed(heartbeat(), sys_status()))
        assert len(messages) >= 6 and len({message.time_usec for message in messages}) == 1
        assert process.poll() is None
        process.send_signal(signal.SIGTERM)
        output, error = process.communicate(timeout=3.)
        assert process.returncode == 0, error.decode()
        assert any(json.loads(line)['connected'] for line in output.splitlines())
        with serial.Serial(path, exclusive=True):
            pass  # Normal handoff completion must imply the RF descriptor is closed.
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate()
        os.close(slave)
        os.close(master)



@pytest.mark.parametrize('terminate, drop_first_marker', [(False, False), (True, False), (False, True)])
def test_pty_rf_bridge_transmits_only_to_radio_and_releases_both_ports(terminate, drop_first_marker):
    import serial
    fc_master, fc_slave = os.openpty()
    rf_master, rf_slave = os.openpty()
    fc_path, rf_path = os.ttyname(fc_slave), os.ttyname(rf_slave)
    script = '''
import sys
from balloon_locator import station_live_status as live
fc_path, rf_path = sys.argv[1:]
open_radio = live.preflight.open_radio
live.preflight.fc_port_readiness = lambda device: ('pass', '', {'device': fc_path})
live.preflight.port_readiness = lambda device: ('pass', '', {})
live.preflight.open_radio = lambda device, baud: open_radio(rf_path, baud)
raise SystemExit(live.main(['--remote-telemetry', '--nonce', '123']))
'''
    process = subprocess.Popen([sys.executable, '-c', script, fc_path, rf_path],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    try:
        assert select.select([process.stdout], [], [], 3.)[0]
        first = json.loads(process.stdout.readline())
        assert first['state'] == 'ready'
        for path in (fc_path, rf_path):
            with pytest.raises(serial.SerialException):
                serial.Serial(path, exclusive=True)
        if drop_first_marker:
            assert select.select([rf_master], [], [], 1.)[0]
            marker = packed(M.MAVLink_ping_message(123, 0, 250, 196), system=251, component=196)
            assert os.read(rf_master, len(marker)) == marker  # Simulated RF loss.
        os.write(fc_master, packed(heartbeat(), sys_status(), estimator(), odometry()))
        if drop_first_marker:
            # Fresh FC frames after the retry must recover; old frames are not queued.
            live.time.sleep(.65)
            os.write(fc_master, packed(heartbeat(), sys_status(), estimator(2000), odometry(2000)))
        if terminate:
            process.send_signal(signal.SIGTERM)
        output, error = process.communicate(timeout=5.)
        assert process.returncode == (130 if terminate else 0), error.decode()
        assert not select.select([fc_master], [], [], .05)[0], 'relay wrote to FC'
        if not terminate:
            finish = json.loads(output.splitlines()[-1])
            assert finish['state'] == 'closed'
            assert finish['radio_tx_bytes'] > 26
            assert select.select([rf_master], [], [], .1)[0]
            receiver = live.TelemetryReceiver(dict(system_id=1, component_id=1), 123)
            receiver.feed(os.read(rf_master, 4096), 10000.)
            # SYS_STATUS remains rate-limited to 1 Hz; recovery must not replay it.
            assert receiver.session_confirmed and receiver.fc_messages >= (3 if drop_first_marker else 4)
            if drop_first_marker:
                assert receiver.status.stamps['ODOMETRY'] == 2000
            assert receiver.status.snapshot(10000., None)['connected']
        for path in (fc_path, rf_path):
            with serial.Serial(path, exclusive=True):
                pass
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate()
        for fd in (fc_master, fc_slave, rf_master, rf_slave):
            os.close(fd)


def _gps_health(present=True, enabled=True, healthy=True):
    message = sys_status()
    bit = M.MAV_SYS_STATUS_SENSOR_GPS
    message.onboard_control_sensors_present = bit if present else 0
    message.onboard_control_sensors_enabled = bit if enabled else 0
    message.onboard_control_sensors_health = bit if healthy else 0
    return message


@pytest.mark.parametrize('flags,reason', [
    ((False, False, False), 'gps_absent'),
    ((True, False, False), 'gps_disabled'),
    ((True, True, False), 'gps_fault'),
])
def test_gps_health_revokes_raw_fix_without_overruling_absolute_estimator(flags, reason):
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), gps(), home(), global_position()), 10.)
    assert state.snapshot(10., None)['home_relative']['valid']
    state.feed(packed(_gps_health(*flags)), 10.2)
    p = state.snapshot(10.2, None)
    assert p['gps']['reason'] == reason and not p['gps']['valid']
    assert not p['global_position']['valid'] and not p['home_relative']['valid']
    state.feed(packed(estimator(flags=M.ESTIMATOR_POS_HORIZ_ABS | M.ESTIMATOR_POS_VERT_ABS)), 10.3)
    p = state.snapshot(10.3, None)
    assert not p['gps']['valid'] and p['home_relative']['valid']


def test_gps_health_expiry_does_not_veto_new_fix():
    state = live.FCStatus(1, 1)
    state.feed(packed(_gps_health(False, False, False)), 1.)
    state.feed(packed(heartbeat(), gps(), home(), global_position()), 6.1)
    p = state.snapshot(6.1, None)
    assert p['gps']['valid'] and p['home_relative']['valid']
