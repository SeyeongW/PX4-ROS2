"""Sensor-only search coverage without access to target position."""
import math
import numpy as np
import pytest
from balloon_locator.gazebo_bridge import raster_search


@pytest.mark.parametrize('vfov',[9.,51.])
def test_search_covers_full_azimuth_and_high_elevation(vfov):
    period=2*math.pi/.6+2.
    count=math.ceil(90/(.75*vfov))+1
    positions=np.array([raster_search(t,vfov) for t in np.arange(0,count*period,.05)])
    assert np.all(np.abs(positions[:,0])<=math.pi)
    assert -math.degrees(positions[:,1].min())==pytest.approx(90.)
    assert positions[:,1].max()==0.
    for start in np.arange(count)*period:
        ring=np.array([raster_search(t,vfov)[0] for t in np.arange(start+2,start+period,.05)])
        assert np.ptp(ring)>6.1
    # Repeatability is independent of any spawned target coordinates.
    np.testing.assert_allclose(raster_search(0,vfov),raster_search(count*period+.001,vfov))


@pytest.mark.parametrize('elapsed,vfov',[(-1,45),(0,0),(0,float('nan'))])
def test_invalid_search_is_rejected(elapsed,vfov):
    with pytest.raises(ValueError):raster_search(elapsed,vfov)


def test_fresh_detection_without_fresh_matched_servo_cannot_keep_old_command():
    import time
    from types import SimpleNamespace
    from balloon_locator.gazebo_bridge import GazeboBridge
    commands=[];publisher=SimpleNamespace(publish=lambda msg:None)
    state=SimpleNamespace(now=lambda:10.,last_tick=10.,last_clock=10.,auto_start=False,target_is_static=True,
        started=True,start_stamp=1.,restoring=False,joints=[0.,0.],joint_stamp=10.,
        status={},status_wall=time.monotonic(),last_visual=10.,last_servo_stamp=1.,
        track_yaw=2.,track_pitch=.2,search_yaw=-.36,search_pitch=-.14,search_yaw_speed=.3,
        stage='tracking',reason='searching',command=commands.append,
        estimate_pub=publisher,status_pub=publisher)
    GazeboBridge.tick(state)
    assert len(commands)==1
    assert commands[0]!=[2.,.2]


@pytest.mark.parametrize('association',['matched','missing_image','missing_info'])
def test_centered_observations_keep_tracking_only_with_matching_image_and_info(association):
    import time
    from collections import deque
    from types import SimpleNamespace
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo,Image
    from vision_msgs.msg import Detection2D,Detection2DArray
    from balloon_locator.gazebo_bridge import GazeboBridge

    clock=[10.];commands=[];publisher=SimpleNamespace(publish=lambda msg:None)
    held=[.2,-.2]
    state=SimpleNamespace(now=lambda:clock[0],last_tick=10.,last_clock=10.,auto_start=False,target_is_static=True,
        started=True,start_stamp=1.,restoring=False,joints=held.copy(),joint_stamp=10.,
        status={},status_wall=time.monotonic(),last_visual=9.1,last_servo_stamp=9.1,
        track_yaw=held[0],track_pitch=held[1],last_aiming_stamp=None,
        images=deque(maxlen=12),camera_info=deque(maxlen=12),
        image_receipts=deque(maxlen=12),last_annotation=None,display_after_stamp=0.,
        search_yaw=-.36,search_pitch=-.14,search_yaw_speed=.3,
        stage='tracking',reason='searching',command=commands.append,
        estimate_pub=publisher,status_pub=publisher,detection_pub=publisher,annotated_pub=publisher)
    # Fresh matched observations keep the held target inside the 10px deadband.
    for stamp in np.arange(10.,13.,.5):
        clock[0]=float(stamp);state.joint_stamp=float(stamp)
        image=Image(width=64,height=48,encoding='rgb8',step=192,data=bytes(64*48*3))
        image.header.frame_id='optical';image.header.stamp=Time(seconds=float(stamp)).to_msg()
        info=CameraInfo(header=image.header,width=64,height=48,distortion_model='plumb_bob')
        info.k=[40.,0.,31.5,0.,40.,23.5,0.,0.,1.]
        if association!='missing_image':GazeboBridge.receive_image(state,image)
        if association!='missing_info':GazeboBridge.receive_camera_info(state,info)
        message=Detection2DArray(header=image.header)
        det=Detection2D(id='opencv_observed');det.bbox.center.position.x=35.5;det.bbox.center.position.y=23.5
        det.bbox.size_x=det.bbox.size_y=8.2;message.detections=[det]
        GazeboBridge.receive_aiming(state,message)
        GazeboBridge.tick(state)

    if association=='matched':
        assert state.last_servo_stamp==clock[0]
        assert commands==[held]*6
    else:
        assert state.last_servo_stamp==9.1
        assert commands[-1]!=held
