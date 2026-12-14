# USB, 센서 시뮬, PX4 SITL의 ROS 영상 전송에 공통으로 사용한다.
# Humble의 localhost 전용 기본 공유 메모리(512 KiB)는 720p 한 장보다 작다.
# 자체 프로필로 UDP를 루프백에 제한한 경우에만 기본 설정을 해제한다.
if [[ "${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}" == rmw_fastrtps_cpp \
      && ! -v FASTRTPS_DEFAULT_PROFILES_FILE && ! -v FASTDDS_DEFAULT_PROFILES_FILE \
      && ! -v FASTDDS_ENVIRONMENT_FILE && ! -f DEFAULT_FASTRTPS_PROFILES.xml ]]; then
  video_profile="$BALLOON_ROOT/balloon_locator/config/fastdds_local_video.xml"
  if [[ ! -f "$video_profile" || ! -r "$video_profile" || ! -s "$video_profile" ]]; then
    launch_error "로컬 영상 전송 설정 파일을 읽을 수 없습니다. $video_profile"
    exit 2
  fi
  export FASTRTPS_DEFAULT_PROFILES_FILE="$video_profile"
  export ROS_LOCALHOST_ONLY=0
else
  export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
fi
