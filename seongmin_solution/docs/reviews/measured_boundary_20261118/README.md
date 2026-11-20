# 실측 SLAM 남측 단차 보존 및 사전 지도 적용 기록

원본: turtlebot4_studio_slam_20261106.zip/maps/studio_final.pgm. SHA-256은 월드 metadata.json 및 실행 prior_application/first_application.json에 기록한다. 사진/도면을 원본 맵 대신 사용하지 않았다.

기존 구현은 남측 벽 전체를 하나의 y 중앙값으로 대체했다. 수정 구현은 원본 occupied 점을 정합한 좌표에서 남측 좌우 벽과 중앙 후퇴 구간, 양쪽 연결면으로 분리한다. 구간별 중앙값을 이용해 휘어짐을 펴고 단차를 보존한다. x=8.270–15.517m 사이 y=0.067m, 나머지 남측 y=0.731m. 이 값은 SLAM 관측의 직선 근사이며 건축 실측 정답을 의미하지 않는다. 다른 벽과 가구 배치의 기존 추정은 그대로다.

`generate_measured_world.py` → `generate_wall_prior.py` 순서로 월드와 고정벽 prior를 함께 갱신한다. 랜덤 장애물/마커 생성기는 새 경계와 물리 표면을 사용하며 정합 노드에는 목표 정답 위치를 전달하지 않는다.

사전 지도는 120개 이상의 지지 벽 셀, 비평행 두 방향, 65% 이상 18cm 내 일치율, 10cm 이하 중앙 오차, 회전 후보 분리 비율 1.03 이상 등의 조건을 3회 연속 통과하면 적용된다. 지도 내부 관측 비율은 적용 임계값이 아니다. 고정벽 점유 셀만 /map에 합성하며 /slam/live_map 원본 SLAM은 지속된다. 과거 실내 자유공간과 가구는 가져오지 않는다.

각 실행의 prior_alignment_events.jsonl에 정합 시도·적용·철회를 누적하고 prior_application에 첫 적용 시각/변환/조건 및 live_before, fused_after 지도를 보관한다. RViz와 실제 RGB는 별도 MP4로 저장한다. 중단된 ex040_r은 보존하고 보정 후 실행은 ex041_r이다. GitHub에 푸시하지 않았다.
