# 맥북에서 마커 관측 위치 제안

깊이 영상에서 두 번 관측한 바닥 물체를 기준으로, 아직 보지 않은 면을 바라볼 지도 좌표와 방향을 제안한다. LiDAR와 깊이 영상에서 통과 가능하다고 관측한 영역으로 경로를 제한한다. 기존 woo_solution의 마커 검출기가 ID를 확정한다. 이 도구의 출력은 ROS 2의 관측 후보와 시각화 경로다. 제안을 자동 주행에 연결하는 기능은 실험 단계다.

## 실행

woo_solution을 맥북에 설치하고 같은 ROS 도메인·네트워크 설정을 사용한다. 아래 명령은 저장소 루트에서 600초 미션마다 한 번 실행한다.

```sh
export AMENT_PREFIX_PATH="$HOME/tb4_demo/macos/.pixi/envs/default"
"$AMENT_PREFIX_PATH/bin/python" -B woo_solution/macos/view_advisor/run_advisor.py
```

기본 입력은 /oakd/stereo/image_raw, /oakd/rgb/camera_info, /scan이다. 장치에 맞춰 --depth, --info, --scan을 지정할 수 있다. 깊이 영상과 CameraInfo의 헤더 시각·프레임이 일치해야 하고 깊이는 RGB에 등록된 16UC1(mm) 또는 32FC1(m)이어야 한다. 640×360과 1280×720를 지원한다. map, odom, base_link, 레이저 및 카메라 사이의 TF를 각 센서 촬영 시각에 조회한다.

실행 중인 woo_solution의 /mission/status에서 경과 시간을 받는다. DDS 발행 시간과 맥북 ROS 시계가 일치하는 경우 2초를 여유로 잡아 잔여 시간을 계산한다. 별도 시뮬레이션 시계를 쓰는 통합 환경은 /demo/mac_object_viewpoint/mission_start에 동일 ROS 시계로 기록한 시작 시각(std_msgs/Header)을 보낼 수 있다. 실행 중지나 완료 뒤 다음 미션을 시작할 때 이 명령도 다시 시작한다.

| 토픽 | 의미 |
|---|---|
| /demo/mac_compact_objects | 물체의 측정 표면, 추정 중심과 두 관측 간 일치 여부 |
| /demo/mac_object_viewpoint | 센서 시각, 만료 시간, map 목표 x·y·yaw, 제안 또는 거절 사유를 포함한 JSON |
| /demo/mac_object_viewpoint/path | RViz에서 볼 수 있는 nav_msgs/Path. 초기 제안은 센서 시각으로부터 1초 후 만료되며 빈 경로를 보낸다. |
| /demo/mac_object_viewpoint/feedback | 외부 주행기가 제안을 수락하거나 도착·복귀를 확인할 때 보내는 실행 영수증. 관측 전용 사용에는 필요 없다. |

## 검증 범위

2m 우회가 필요했던 시뮬레이션 사례에서 맥북이 고른 관측 지점은 기존에 놓친 마커 910을 6프레임 연속 판독할 수 있었다. 재생에서 왕복에 35.21초가 들었다. 고정된 16개 주행의 우회·복귀·시간 제한을 모두 반영했을 때 34개의 기존 확정 중 20개를 유지하고, 새 마커 1개를 왕복 후 판독했다. 다른 새 마커 1개는 편도 도착에서만 읽혔다. 실물 거절 기록 29장에서는 벽과 의자도 물체로 검출됐다. 새 상자를 제안한다는 이유만으로 정확한 마커 위치나 실물 통행 가능성을 보장할 수 없다.

compact_weights.npz는 절차적으로 생성한 장면에서 학습한 깊이 기반 모델이다. 이 실행에는 외부 모델 다운로드가 필요하지 않다. 실험용 MLX 영상 판별기와 V-JEPA 2는 별개로 평가했다.
