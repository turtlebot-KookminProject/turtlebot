# 첫 통과 관측

`ryeol_solution`은 일반 탐색 이동 중 Nav2의 `/plan`을 받아 현재 위치의 미관측 옆면과
전방 1.5 m 안에서 곧 정면으로 볼 수 있는 면을 비교한다. 근거리에서 돌아볼 가치가 있고
정차와 회전이 안전할 때는 기존 Nav2 Spin으로 관측한다. 마커 확인이 우선이며,
일시 중단한 목적지는 현재 지도와 금지 구역을 확인한 뒤 이어서 이동한다.
Nav2 취소 결과는 최대 2초, 취소 확인 뒤 정차는 별도로 최대 3초 기다린다.
로그에서 두 만료 사유는 각각 `cancel_timeout`, `settle_timeout`으로 기록한다.

표면의 위치와 바라본 방향을 함께 기록한다. 각 방향에 신선한 RGB-D 관측이 세 번
들어와야 관측 기록에 남긴다. 통과한 위치와 계획상 보일 것으로 예상한 면은
이 기록에 포함하지 않는다. 로그의 `transit_glance_start`, `transit_glance_end`,
`first_pass_resume`으로 정차와 복귀를 확인할 수 있다.

새 동작은 기본으로 켜진다. 기준 실험은 실행 전에
`TB4_AUTOPILOT_PARAMS='{"first_pass_observation":false}'`를 내보내 다른 조건을 동일하게 둔다.
SIL을 실행할 때는 `TB4_DEMO_DIR`에 이 폴더의 `demo` 경로를 지정하고, ROS 패키지는
이 폴더의 `ws_src`를 별도 워크스페이스에 빌드해 사용한다.
