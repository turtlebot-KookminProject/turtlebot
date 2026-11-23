# 맥북 판독 위치 제안의 입력과 출력 저장

미션과 같은 ROS 도메인·유선 DDS 환경을 갖춘 맥북 터미널에서 실행한다. 기존 맥북 설치 경로는 `$HOME/tb4_demo/macos/.pixi/envs/default`이다. 저장소 루트에서 아래 명령을 시작한 뒤 관측을 마치면 Ctrl+C로 MCAP을 닫는다. 출력 디렉터리는 실행할 때마다 새 이름을 쓴다.

```sh
sh woo_solution/macos/view_capture/record.sh "$PWD/view_inputs_$(date +%Y%m%d_%H%M%S)"
```

기본 OAK-D 등록 깊이와 RGB CameraInfo, 압축 RGB 영상, LiDAR, 동적·정적 TF, 미션 상태를 구독한다. 별도 터미널에서 위치 제안기를 실행하면 감지 물체, 지도 좌표·방향 제안과 경로도 같은 bag에 기록한다. 센서 토픽명은 스크립트와 QoS 파일에 명시돼 있다. [맥북 위치 제안기](../view_advisor/README.md)

정적 TF와 미션 상태에는 기존 발행 값을 뒤늦게 구독해도 받을 수 있는 QoS를 사용한다. M4 Pro 로컬 DDS 재현 시험에서 기록한 연속 깊이, 같은 시각의 CameraInfo, 선행 LiDAR와 TF로 제안을 다시 계산해 실행 중 발행 값과 일치하는 것을 확인했다. 실물 주행에서의 수신률과 저장 부하는 별도 측정 대상이다.
