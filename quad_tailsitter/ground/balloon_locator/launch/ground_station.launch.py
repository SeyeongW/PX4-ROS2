"""SIYI sensor station only. Never starts the MAVLink bridge or aircraft scripts."""
from pathlib import Path
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, LogInfo, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from balloon_locator.hardware_check import STATION_MODES, load_parameters, station_plan


def setup(context):
    config = LaunchConfiguration('config').perform(context)
    mode = LaunchConfiguration('mode').perform(context)
    parameters, nodes, report = station_plan(load_parameters(config), mode)
    if not report['mode_configured']:
        raise ValueError('Hardware mode is not configured: ' + '; '.join(report['errors'] + report['blockers']))
    actions = [LogInfo(msg=f'SIYI {mode} mode; motion enabled: {mode == "track"}; no aircraft commands.')]
    if report['blockers']:
        actions.append(LogInfo(msg='Coordinate readiness: ' + '; '.join(report['blockers'])))
    for name in nodes:
        # Console-script shebangs can select system Python and lose the YOLO venv.
        node = Node(executable=sys.executable, arguments=['-m', f'balloon_locator.{name}'], name=name,
                    parameters=[parameters[name], {'use_sim_time': False}], output='screen')
        def stopped(event, launch_context, name=name):
            if launch_context.is_shutdown:
                return []
            return [EmitEvent(event=Shutdown(reason=f'Required sensor node exited: {name} ({event.returncode})'))]
        actions.extend([RegisterEventHandler(OnProcessExit(target_action=node, on_exit=stopped)), node])
    return actions


def generate_launch_description():
    config = Path(get_package_share_directory('balloon_locator')) / 'config/balloon_locator.yaml'
    return LaunchDescription([DeclareLaunchArgument('config', default_value=str(config)),
                              DeclareLaunchArgument('mode', default_value='preview', choices=list(STATION_MODES)),
                              OpaqueFunction(function=setup)])
