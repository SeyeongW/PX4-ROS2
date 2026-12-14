"""Temporary Gazebo camera experiments with independent truth evaluation.

Only world authoring and the read-only observer receive placement metadata.
Detection, TF-based localization and visual steering have no target truth input.
"""
import argparse
import json
import math
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import tempfile
import time

import cv2
import rclpy
import yaml

from .balloon_detector import RED_HSV_RANGES
from .gazebo_scene import GROUND_CAMERA_PROFILES
from .detector_backend import validate_backend_configuration
from .sensor_sim_scene import make_sensor_world, sample_target, validate_sway
from .sensor_sim_observer import SensorObserver


def arguments(argv=None):
    p=argparse.ArgumentParser(description='카메라 검출·좌표만 Gazebo 검증: 비행·실물 IO 없음')
    p.add_argument('--seed',type=int,help='생략하면 새 seed. 출력 seed로 같은 배치 재현')
    p.add_argument('--trials',type=int,default=1)
    p.add_argument('--radius',type=float,default=50.,help='원 안 면적균일 배치, 최대 수평거리(m)')
    p.add_argument('--height-min',type=float,default=5.)
    p.add_argument('--height-max',type=float,default=20.)
    p.add_argument('--sway-amplitude',type=float,default=0.,
                   help='초기 중심에서 좌우 ±m 흔들림(0..2); .5는 전체 폭 1m, 기본 정지')
    p.add_argument('--sway-period',type=float,default=3.,
                   help='무작위 좌우 지점 사이의 부드러운 이동 시간(.5..60초)')
    p.add_argument('--profile',choices=tuple(GROUND_CAMERA_PROFILES),default='a8_mini_720p')
    p.add_argument('--detector-backend',choices=('opencv','yolo_opencv'),default='opencv')
    p.add_argument('--yolo-model-path',default='',help='학습한 로컬 .pt 파일; 자동 다운로드 없음')
    p.add_argument('--yolo-class-id',type=int,default=-1,help='학습 모델의 풍선 클래스 번호를 명시')
    p.add_argument('--yolo-confidence',type=float,default=.5)
    p.add_argument('--yolo-imgsz',type=int,default=640)
    p.add_argument('--yolo-device',default='cpu',help='추론 장치(cpu 또는 설치된 GPU 번호)')
    p.add_argument('--yolo-color-candidate-rois',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--yolo-acquisition-tiles',action=argparse.BooleanOptionalAction,default=False,
                   help='최초 탐색용 분할 추론; 정지 카메라용 시간 추적은 사용하지 않음')
    p.add_argument('--seconds',type=float,default=360.,help='trial별 최대 실제 경과시간')
    p.add_argument('--sim-seconds',type=float,default=240.,help='trial별 최대 시뮬레이션 시간')
    p.add_argument('--stop-after-valid',type=int,default=0,help='유효 좌표 N프레임 및 10초 연속 중앙 추적 검증 후 종료')
    p.add_argument('--max-error-m',type=float,default=1.,help='검증 최대 3D 오차 기준; locator 가드를 바꾸지 않음')
    p.add_argument('--headless',action='store_true',help='실제 Gazebo 렌더링 유지, 미리보기 창만 생략')
    p.add_argument('--mirror-view',action=argparse.BooleanOptionalAction,default=False,
                   help='기본은 원본 방향. 이 옵션은 대시보드 표시만 좌우로 반전합니다.')
    p.add_argument('--plugin-dir',type=Path,help='재사용할 CMake 빌드 폴더. 현재 소스로 다시 확인·빌드; 생략 시 임시 빌드')
    args=p.parse_args(argv)
    try:
        sample_target(seed=args.seed,radius_m=args.radius,height_min_m=args.height_min,height_max_m=args.height_max)
        validate_sway(args.sway_amplitude,args.sway_period)
    except ValueError as error:p.error(str(error))
    if (not 1<=args.trials<=100 or args.stop_after_valid<0
            or any(not math.isfinite(x) or x<=0 for x in (args.seconds,args.sim_seconds,args.max_error_m))):
        p.error('trials, time limits and error criterion must be finite positive values')
    try:
        validate_backend_configuration(args.detector_backend, **{name:getattr(args,name) for name in
            ('yolo_model_path','yolo_class_id','yolo_confidence','yolo_imgsz','yolo_device')})
    except ValueError as error:p.error(str(error))
    if args.detector_backend=='yolo_opencv':
        args.yolo_model_path=str(Path(args.yolo_model_path).expanduser().resolve())
    return args


def detector_parameters(args):
    """Only requested detector settings, never simulation placement truth."""
    return {name:getattr(args,name) for name in
        ('detector_backend','yolo_model_path','yolo_class_id','yolo_confidence','yolo_imgsz',
         'yolo_device','yolo_color_candidate_rois','yolo_acquisition_tiles')}


def stop_group(process):
    """Reap children even when their ROS/Gazebo parent already exited."""
    for sig,wait in ((signal.SIGINT,3.),(signal.SIGTERM,2.),(signal.SIGKILL,1.)):
        try:os.killpg(process.pid,sig)
        except ProcessLookupError:break
        try:process.wait(timeout=wait)
        except subprocess.TimeoutExpired:continue
        # The group may still contain a descendant after its leader exits.
        if sig!=signal.SIGKILL:
            try:os.killpg(process.pid,signal.SIGTERM)
            except ProcessLookupError:pass
    process.wait()


def build_plugins(workspace,runtime,build=None):
    build=build or runtime/'plugin_build'
    with (runtime/'plugin_build.log').open('w') as log:
        for command in (["cmake","-S",str(workspace/'support/jol_sim'),"-B",str(build),
                         "-DCMAKE_BUILD_TYPE=Release"],
                        ["cmake","--build",str(build),"--parallel","2"]):
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                print((runtime/'plugin_build.log').read_text()[-6000:],file=sys.stderr)
                raise RuntimeError('sensor_plugin_build_failed')
    return build


def trial(args,workspace,runtime,plugins,seed,stop):
    world,scenario=make_sensor_world(workspace/'support/jol_sim',seed=seed,
        radius_m=args.radius,height_min_m=args.height_min,height_max_m=args.height_max,
        camera_profile=args.profile,sway_amplitude_m=args.sway_amplitude,sway_period_sec=args.sway_period)
    world_path=runtime/'sensor.world';world_path.write_text(world)
    optics=GROUND_CAMERA_PROFILES[args.profile]
    vfov=math.degrees(2*math.atan(math.tan(math.radians(optics['hfov_deg']/2))*optics['height']/optics['width']))
    params={
        'balloon_detector_node':dict(use_sim_time=True,image_topic='/jol/camera/image_raw',
            process_scale=1.,hsv_ranges=list(RED_HSV_RANGES),
            **detector_parameters(args)),
        'balloon_locator_node':dict(use_sim_time=True,pose_source='tf',fixed_frame='world',
            camera_info_topic='/jol/camera/camera_info',calibration_valid=True,require_camera_info=True,
            balloon_diameter_m=.30,image_width=float(optics['width']),image_height=float(optics['height']),
            hfov_deg_at_1x=optics['hfov_deg'],max_measurement_age_sec=2.,min_samples=3,
            center_tolerance_deg=2.5,forget=.88,min_gate_samples=8,**optics['locator']),
        'balloon_gazebo_bridge':dict(use_sim_time=True,auto_start=True,search_raster=True,
            search_vertical_fov_deg=vfov,gimbal_pitch_limit_deg=90.,
            target_is_static=args.sway_amplitude==0.)}
    config=runtime/'nodes.yaml'
    config.write_text(yaml.safe_dump({n:{'ros__parameters':p} for n,p in params.items()}))
    clock=runtime/'clock.yaml';clock.write_text(yaml.safe_dump({'/gazebo':{'ros__parameters':{'publish_rate':100.}}}))
    env=dict(os.environ,ROS_LOG_DIR=str(runtime/'ros'),GAZEBO_LOG_PATH=str(runtime/'gazebo'),
        GAZEBO_PLUGIN_PATH=str(plugins)+os.pathsep+os.environ.get('GAZEBO_PLUGIN_PATH','/opt/ros/humble/lib'))
    processes=[];logs=[];observer=None
    def launch(name,command):
        log=(runtime/(name+'.log')).open('w');logs.append(log)
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        processes.append((name,process))
    print('SIMULATION_SCENARIO '+json.dumps(scenario,allow_nan=False),flush=True)
    try:
        launch('gazebo',['gzserver','--verbose','--seed',str(scenario['seed']),str(world_path),
            '-s','libgazebo_ros_init.so','-s','libgazebo_ros_factory.so','--ros-args','--params-file',str(clock),'--'])
        for module in ('balloon_detector_node','balloon_locator_node','gazebo_bridge'):
            launch(module,[sys.executable,'-c',f'from balloon_locator.{module} import main; main()',
                '--ros-args','--params-file',str(config)])
        if not args.headless:
            launch('dashboard',[sys.executable,'-m','balloon_locator.hardware_ui','--mode','sensor-sim',
                                '--mirror-view' if args.mirror_view else '--no-mirror-view'])
        observer=SensorObserver(scenario,view=False,max_error_m=args.max_error_m)
        start=time.monotonic();last_report=start;sim_time=0.
        while rclpy.ok() and not stop[0] and not observer.quit:
            rclpy.spin_once(observer,timeout_sec=.05)
            sim_time=observer.get_clock().now().nanoseconds*1e-9
            elapsed=time.monotonic()-start
            if elapsed>=args.seconds or sim_time>=args.sim_seconds:break
            if (args.stop_after_valid and len(observer.after_start_stamps)>=args.stop_after_valid
                    and observer.result()['passed']):break
            dead=[name for name,p in processes if p.poll() is not None]
            if dead == ['dashboard'] and next(p for name,p in processes if name=='dashboard').returncode == 0:
                observer.quit=True
                break
            if dead:raise RuntimeError('required_process_exited: '+', '.join(dead))
            if time.monotonic()-last_report>10:
                print(f"SIM_PROGRESS seed={scenario['seed']} sim={sim_time:.1f}s frames={observer.images} "
                      f"detections={observer.detected_frames} valid={len(observer.errors)} "
                      f"reason={observer.status.get('reason','waiting')}",flush=True)
                last_report=time.monotonic()
        result=observer.result()
        result.update(wall_seconds=time.monotonic()-start,simulation_seconds=sim_time)
        print('SIMULATION_RESULT '+json.dumps(result,allow_nan=False),flush=True)
        return result,observer.quit
    except Exception:
        for name,_ in processes:
            logpath=runtime/(name+'.log')
            if logpath.exists():print(name+':\n'+logpath.read_text(errors='replace')[-2500:],file=sys.stderr)
        raise
    finally:
        for _,p in reversed(processes):stop_group(p)
        if observer is not None:observer.destroy_node()
        for log in logs:log.close()


def camera_trial(argv):
    """Keep the scene and the reader in different processes, without a truth publisher."""
    from .sensor_sim_scene import make_camera_world
    from .zoom_review import add_review_profile
    parser = argparse.ArgumentParser(prog='balloon-sim camera', allow_abbrev=False,
        description='고정 카메라 영상 수신과 검출만 확인합니다. 기체와 비행제어기는 실행하지 않습니다.')
    parser.add_argument('--model', required=True, type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--device', required=True, help=argparse.SUPPRESS)
    parser.add_argument('--seconds', type=float, help='첫 영상부터 검사할 시간(초). 창 모드는 기본 Q로 종료, 무창은 기본 60초')
    parser.add_argument('--headless', action='store_true', help='창 없이 수신과 검출 건수만 출력')
    add_review_profile(parser)
    parser.add_argument('--balloon-diameter-m', type=float, default=.20,
                        help='영상 시험 풍선 지름(m). 실물 관제 기본값 0.20, 기존 비교 조건 0.30')
    parser.add_argument('--empty', action='store_true', help='풍선을 제거한 장면에서 오검출 확인')
    parser.add_argument('--stadium', action='store_true', help='청주대 종합운동장 무대에서 운동장 쪽을 봅니다')
    args = parser.parse_args(argv)
    if not .01 <= args.balloon_diameter_m <= 5.:
        parser.error('풍선 지름은 0.01~5m 사이여야 합니다.')
    if ((args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0))
            or not args.model.is_file()):
        parser.error('양수인 검사 시간과 로컬 모델 파일이 필요합니다.')
    workspace = Path(os.environ.get('BALLOON_WORKSPACE_ROOT', Path(__file__).resolve().parents[2]))
    topic = '/camera_check/img_' + secrets.token_hex(8)
    reader = [sys.executable, '-m', 'balloon_locator.sim_camera_review',
              '--topic', topic, '--device', args.device, '--model', str(args.model.resolve()),
              '--profile', args.profile]
    if args.seconds is not None or args.headless:
        reader.extend(['--seconds', str(args.seconds or 60.)])
    if args.headless:
        reader.append('--headless')
    with tempfile.TemporaryDirectory(prefix='balloon_camera_', dir=os.getenv('XDG_RUNTIME_DIR')) as temp:
        root = Path(temp)
        world = root/'camera.world'
        stadium_dir = workspace/'balloon_locator/worlds/cju_stadium' if args.stadium else None
        world.write_text(make_camera_world(workspace/'support/jol_sim', image_topic=topic,
                                           empty=args.empty, stadium_dir=stadium_dir,
                                           diameter_m=args.balloon_diameter_m))
        scene = '풍선 없음' if args.empty else f'풍선 지름 {args.balloon_diameter_m:g}m · 사선거리 30m'
        print(f'고정 카메라 영상 시험 · {scene}', flush=True)
        env = dict(os.environ, TMPDIR=temp, ROS_LOG_DIR=str(root/'ros'), XDG_CACHE_HOME=str(root/'cache'),
                   GAZEBO_LOG_PATH=str(root/'gazebo'), YOLO_CONFIG_DIR=str(root/'yolo'))
        viewer_env = {k:v for k,v in env.items() if not k.startswith('GAZEBO_')}
        jobs = []
        with (root/'gazebo.log').open('w') as log:
            previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
            try:
                gazebo = subprocess.Popen(['gzserver', str(world), '-s', 'libgazebo_ros_init.so'],
                    start_new_session=True, env=dict(env, HOME=temp), stdout=log, stderr=subprocess.STDOUT)
                jobs.append(gazebo)
                viewer = subprocess.Popen(reader, start_new_session=True, env=viewer_env)
                jobs.append(viewer)
                while viewer.poll() is None:
                    if gazebo.poll() is not None:
                        print('Gazebo 종료 · 영상 수신 불가', file=sys.stderr)
                        return 2
                    time.sleep(.1)
                code = viewer.returncode
            except KeyboardInterrupt:
                code = 130
            finally:
                signal.signal(signal.SIGTERM, previous)
                for job in reversed(jobs):
                    stop_group(job)
            if jobs and jobs[0].returncode not in (0, -signal.SIGINT, -signal.SIGTERM):
                print(f'Gazebo 비정상 종료 · {jobs[0].returncode}', file=sys.stderr)
                return code or 1
            return code


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ['--image-only']:
        return camera_trial(argv[1:])
    args=arguments(argv);cv2.setNumThreads(1)
    print('SIMULATION_DETECTOR '+json.dumps(detector_parameters(args),allow_nan=False),flush=True)
    workspace=Path(os.environ.get('BALLOON_WORKSPACE_ROOT',Path(__file__).resolve().parents[2]))
    stop=[False]
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *_:stop.__setitem__(0,True))
    with tempfile.TemporaryDirectory(prefix='balloon_sensor_',dir=os.environ.get('XDG_RUNTIME_DIR')) as name:
        runtime=Path(name)
        os.environ.update(ROS_LOG_DIR=str(runtime/'observer_ros'),XDG_CACHE_HOME=str(runtime/'cache'))
        plugins=build_plugins(workspace,runtime,args.plugin_dir.resolve() if args.plugin_dir else None)
        for plugin in ('libjol_turret.so','libjol_scenario.so'):
            if not (plugins/plugin).is_file():raise RuntimeError('missing_current_source_plugin: '+plugin)
        seed=args.seed if args.seed is not None else sample_target()['seed']
        results=[]
        try:
            for i in range(args.trials):
                if stop[0]:break
                trialdir=runtime/f'trial_{i}';trialdir.mkdir()
                rclpy.init(args=[])
                try:result,closed=trial(args,workspace,trialdir,plugins,(seed+i)%2**32,stop)
                finally:
                    if rclpy.ok():rclpy.shutdown()
                results.append(result)
                if closed:break
        finally:cv2.destroyAllWindows()
        print('SIMULATION_SUMMARY '+json.dumps(dict(trials=len(results),passed=sum(r['passed'] for r in results),
            results=results,recordings_saved=False,hardware_or_flight_started=False),allow_nan=False),flush=True)
        return 0 if results and all(r['passed'] for r in results) else 2


if __name__=='__main__':raise SystemExit(main())
