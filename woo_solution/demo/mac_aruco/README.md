# Mac ArUco Nano 탐지기

연습과 실전 실행본의 기본 프로필은 VM에서 촬영 시각과 광학 좌표계가 일치하는 RGB-D를 묶고, Mac CPU에서 DICT_ARUCO_ORIGINAL의 ID와 네 모서리를 판독한다. VM은 깊이, 마커 형상, 흰 여백을 검사하고 촬영 당시 좌표 변환을 적용한다. 지도 확정은 기존 다중 관측 규칙을 따른다.

Mac의 worker.py는 사용자 로그인 시 com.woo.tb4-aruco-nano 서비스로 실행된다. OpenCV C++ 라이브러리는 Mac의 tb4_demo/macos Pixi 환경을 사용한다. 같은 폴더에서 build.sh를 실행하면 libnano.dylib를 다시 빌드할 수 있다. 포함한 Nano 소스 버전과 라이선스는 UPSTREAM 및 LICENSE에 있다.

전송에는 Parallels 전용 공유 폴더 woo_aruco_frames를 쓴다. Mac 경로는 ~/Library/Caches/com.woo.tb4-aruco-frames, VM 경로는 /media/psf/woo_aruco_frames다. 요청별로 원본 시각, 좌표계, 영상 크기, 원본 또는 흔들림 복원 여부를 대조한다. 처리가 끝난 임시 파일은 정리된다.

Mac 응답이 150 ms 안에 돌아오지 않으면 해당 영상은 VM의 OpenCV로 검사한다. 처리 중 새 RGB-D가 여러 쌍 도착하면 가장 최근 쌍을 다음에 처리한다. 실기 결과 폴더 perception_metrics.json의 nano_requests_ok, opencv_fallback_calls, superseded_pairs, pairs_processed로 동작을 구분할 수 있다.

새 Mac·VM 조합에서는 Parallels의 해당 VM 공유 폴더 설정에 위 Mac 경로를 읽기·쓰기 이름 `woo_aruco_frames`로 추가한다. VM에서 공유 폴더가 마운트되었는지 확인한 뒤 Mac에서 아래 명령으로 검출기를 빌드하고 실행할 수 있다. 현재 운영 Mac은 로그인 서비스가 이 작업자를 실행한다.

```bash
cd woo_solution/demo/mac_aruco
bash build.sh
"$HOME/tb4_demo/macos/.pixi/envs/default/bin/python" -m unittest test_nano
"$HOME/tb4_demo/macos/.pixi/envs/default/bin/python" worker.py
```
