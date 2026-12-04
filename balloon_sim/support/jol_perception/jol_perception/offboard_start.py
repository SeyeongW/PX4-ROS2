"""Shared OFFBOARD start decisions; callers own state and send commands."""
import math


def start_block_reason(*, ready, landed, armed, phase,
                       mode_service_ready, arm_service_ready):
    if not ready or not landed:
        return 'fresh_landed_EKF_reference_and_prestream_required'
    if armed or phase in ('arming', 'tracking', 'landing'):
        return 'duplicate_start_or_airborne_vehicle'
    if not mode_service_ready or not arm_service_ready:
        return 'MAVROS_mode_and_arming_services_required'
    return ''


def arming_action(*, now, start_time, fresh, armed, mode, mode_ack, arm_requested):
    if (not fresh or start_time is None or not math.isfinite(now)
            or not math.isfinite(start_time) or not 0. <= now-start_time <= 10.):
        return 'land', 'PX4_arming_timeout_or_feedback_lost'
    if armed and mode == 'OFFBOARD':
        return 'tracking', ''
    if mode_ack and mode == 'OFFBOARD' and not arm_requested:
        return 'request_arm', ''
    return 'wait', ''
