# 수업 PDF 전체 검토와 프로젝트 적용안

검토일: 2026-11-19. `수업자료`의 PDF 5개, 총 138쪽을 읽고 현재 소스와 대조했다. 별도로 루트 `OSP_final_project.pdf`의 과제 규칙·평가 항목도 확인했다. 페이지는 PDF의 1부터 시작하는 순서다. 이 문서는 검토 결과이며 주행 코드·설정을 변경하거나 새 실험을 실행하지 않았다. 기존 ex031_r의 68개 테스트 통과는 과거 검증 기록이고 이번 제안의 검증 결과가 아니다.

결론: 기존 SLAM Toolbox + SmacPlanner2D + RPP + RGB-D 구조를 기반으로, **실기 센서/시각 정합 → 마커 관측의 불확실성·지도 보정 대응 → 탐색과 촬영의 정렬 조건 분리 → 실제 카메라 관측 기반 탐색** 순으로 보완하는 것이 적절하다. MPPI는 별도 비교 실험 후보다. 아래 예상 효과는 코드와 강의 원리에서 도출한 판단이며 성능 향상을 실측한 수치는 없다.

## 1. 확인한 자료 전부

| 자료 | 쪽수 | 핵심 내용 | 우리 프로젝트와의 연결 |
|---|---:|---|---|
| [Lec13 Setup](../../../수업자료/Lec13_Turtlebot4_Setup.pdf) | 14 | 센서, 노트북/라즈베리파이 역할, LAN·DDS·multicast·domain·RMW | 실기에서 토픽이 안 보이거나 로봇이 가만히 있는 문제의 진단 |
| [Lec15 SLAM](../../../수업자료/Lec15_Turtlebot4_SLAM.pdf) | 14 | RGB/깊이, 시간 동기화, scan matching·pose graph·loop closure, sync/async, 저장·AMCL·TF·격자 | 지도 휨, TF 지연, 매핑 후 탐색 전환, 센서 정합 |
| [Lec15 Nav2](../../../수업자료/Lec15_Turtlebot4_Nav2.pdf) | 29 | Nav2 구성·costmap·NavFn·MPPI·Action·피드백·취소 | 장애물 회피, 속도·도착 조건, 미션 제어 |
| [Lec16 Bayes Filter](../../../수업자료/Lec16_Localization1_BayesFilter.pdf) | 42 | 위치 belief·지도 표현·확률·prediction/correction·Markov/histogram localization | 반복 관측의 신뢰도, 불확실성을 고려한 관측 정책 |
| [Lec17 Gaussian Filters](../../../수업자료/Lec17_Localization2_GaussianFilters.pdf) | 39 | Gaussian·KF·EKF·range/bearing·ID 대응·validation gate | 마커 위치 융합과 이상치 제거, 알려진 마커와 미지 마커 구분 |

모든 페이지의 텍스트를 확인하고 MPPI 및 EKF의 validation gate·랜드마크 도식은 렌더링하여 추가 확인했다. Nav2 3쪽은 검은 미디어 영역으로 렌더링되어 그 영역의 내용을 추측하지 않았다. [inventory.json](inventory.json)에 각 PDF의 SHA256·쪽수·쪽별 추출 문자 수를 기록했다. Lec16/17이 예고하는 Lec18/19 파일은 이 폴더에 없으며 읽었다고 가정하지 않았다.

## 2. 이미 적용돼 있어 유지할 것

- `/navigate_to_pose` Action으로 목표·피드백·결과·취소를 관리한다. `explorer.py`의 `send/feedback/finished` 및 진행 정체 감지가 해당한다. Nav2 13~19쪽의 권장 구조와 일치한다. `/goal_pose` 단발 발행으로 바꿀 이유가 없다.
- 새 SLAM의 occupancy grid, TF map→odom→base_link, 원점/해상도를 읽는 격자 변환이 있다. `core.py`는 회전 원점과 음수 좌표도 처리한다. SLAM 10·14쪽 내용이 이미 반영돼 있다.
- `slam.yaml`에 scan matching과 loop closing이 켜져 있다. 루프 클로저를 단순히 활성화하는 변경만으로 추가 해결이 되지는 않는다.
- RGB-D로 크기 사전정보 없이 마커 위치를 구하고 Original ArUco 사전을 쓴다. 과제 3~4쪽의 비공개 ID·서로 다른 크기 조건에 맞는다. 고정 크기 PnP로 대체하지 않는다.
- 지도와 ID·좌표 파일, RViz 표시, 600초 wall-clock 제한, 시작/종료 속도 게이트가 있다.
- launch에서 Nav2 반경을 기본 0.25m로 재작성한다. `nav2.yaml` 원본에 0.23m가 있다고 현재 실행 반경도 0.23m라고 판단하면 안 된다.

## 3. 적용 우선순위와 구체적 변경 지점

### A. 실기 1순위: 시간 동기화·카메라 정합을 실행 전 확인

근거: Setup 7~14쪽, SLAM 2·4~5·10쪽, Nav2 9쪽.

현재 `stack.launch.py`는 실기용 토픽을 명시하도록 하고 `use_sim_time=false`를 지원한다. 그러나 LAN/DDS 상태, 실제 RGB/깊이/odom/scan 시간 차이를 묶어서 판정하는 실행 전 진단은 없다. 검출기는 RGB-D 동기 허용차 25ms, 영상 TF 대기 만료 250ms, 캡처 시 odom 시각 차이 300ms를 사용한다. 기기 간 시계가 틀리면 좋은 영상도 버려질 수 있다.

적용안: 읽기 전용 `check_robot_ready.py`를 만들어 domain/RMW·토픽 타입·수신 주기·timestamp 지연·TF 연결·RGB/depth/info 정합 상태를 보고한다. 실기 사전 준비에서 강의의 Create3 기준 시간 동기화 절차와 multicast 경로를 확인한다. 임무 중 시계를 바꾸지 않는다. Gazebo는 공통 `/clock`이므로 실기 시계 변경 절차를 적용하지 않는다.

주의: 강의의 SLAM timeout 1.5초, Nav2 tolerance 1초는 시간 오차 대응 설정 예시다. 현재 값 0.5초를 무조건 늘리면 원인 진단을 가릴 수 있다. 또한 timeout은 TF를 기다리는 한도이며 센서 시계 자체를 맞추는 기능은 아니다. 실제 지연을 측정한 뒤 결정한다.

SLAM 2쪽에 RGB preview와 stereo depth가 나열돼 있지만 두 영상을 그대로 같은 픽셀로 결합해도 된다는 뜻은 아니다. RGB에 등록된 depth와 해당 해상도의 rectified CameraInfo가 필요하다. 현재 검출기는 비영(非零) distortion 계수나 해상도 불일치 시 처리를 거절한다. 실기에서 이 조건부터 확인해야 한다.

검증: 주행 전 30초 정도 측정한 수신 주기·지연 분포와 TF 누락률을 저장한다. 정확한 영상 시각 TF 대기/만료 수 및 촬영 누락을 비교한다. 50ms는 강의의 시간 동기화 목표 예시로 사용하고 모든 센서의 보장값으로 취급하지 않는다.

### B. 마커 위치: 중앙값 + 고정 0.5m gate에서 불확실성 관리로

근거: Lec16 5~11·21~22·42쪽, Lec17 5~11·26~30·37~38쪽.

현재 `core.py:LandmarkTrack`은 최대 30개의 관측 중앙값을 쓰고, 기존 위치에서 0.5m 이상 벗어나면 거절한다. 최단 관측거리의 1.25배보다 먼 관측도 거절한다. `marker_detector.py`는 3회 관측과 2m 이내 접근으로 confirmed 상태를 부여한다. 공분산·관측 방향 다양성은 기록하지 않는다.

문제 가능성: 같은 자리에서 연속 3프레임은 독립적인 검증이 아니다. 초기 추정이 잘못되거나 SLAM 보정으로 좌표가 바뀌면 이후 올바른 관측도 고정 gate 때문에 거절할 수 있다. 이는 코드에서 확인한 위험이며 ex031_r의 실패 원인으로 입증된 것은 아니다.

적용안: ID별 위치 평균·공분산·관측 시각·카메라 pose·관측 품질을 저장한다. 깊이 표본의 산포, 마커 픽셀 크기, 관측 거리·각도에서 측정 신뢰도를 추정하고 가까운 좋은 관측에 더 큰 가중치를 준다. covariance가 확보되면 innovation과 S를 이용한 Mahalanobis gate로 이상치를 판단한다. 초기화에는 robust median/다중 관측을 유지하고 gate에 갇힌 track의 재초기화 경로도 둔다. 시점/방향이 충분히 다른 관측 또는 짧은 안정 관측 구간으로 확정을 보강한다.

독립성 주의: 같은 SLAM pose 오차를 공유하는 연속 프레임을 독립 측정으로 모두 융합하면 covariance가 과도하게 작아진다. keyframe 관측 제한, 오차 하한, 보수적인 융합을 사용하고 측정 잡음은 실측 보정한다. TF만으로 pose covariance를 얻을 수는 없다.

Lec17의 EKF localization은 **지도에 마커 위치가 알려져 있다**는 전제다. 우리 마커는 랜덤 배치이고 미지이므로 먼저 LiDAR SLAM pose를 이용한 landmark mapping에 KF/EKF 원리를 적용한다. 같은 SLAM으로 추정한 마커를 독립적인 정답처럼 다시 로봇 pose 보정에 넣지 않는다. 로봇·마커를 함께 추정하려면 상관관계를 다루는 SLAM 설계가 별도로 필요하다.

검증: 거리/각도별 위치 오차, 거짓 ID 확정률, 첫 관측 편향 후 회복, 관측 누락 후 재관측, 큰 지도 보정 뒤 track 회복을 평가한다. 평가 전용 정답을 노드에 주입하지 않는다.

### C. SLAM 보정과 마커 좌표의 일관성, pose graph 저장

근거: SLAM 3·7~11쪽.

중요한 현재 동작: `MAPPING → SEARCHING`은 탐색 정책 변경과 `mapping/map.*` snapshot 저장이다. `stack.launch.py`는 계속 online_async SLAM을 실행하고 `slam.yaml`도 mode=mapping이다. AMCL이나 고정 지도 모드로 전환한 상태가 아니다.

현재 landmark samples는 관측 당시 map 좌표의 점만 보관한다. SLAM이 과거 pose를 최적화해도 저장된 마커·captured metadata·관측 영역 기록을 해당 수정 pose로 재투영하지 않는다. `mission.save()`는 PGM/YAML을 저장하지만 posegraph serialization 요청은 없다.

적용안: 원시 카메라 관측과 timestamp 및 해당 trajectory keyframe 연결을 보관하여, 보정된 trajectory를 사용할 수 있을 때 마커를 재계산한다. 큰 map→odom 보정에는 과거 track의 불확실성 확대·재관측을 적용하고 진행 중 목표를 재평가한다. **최신 map→odom 하나로 전체 과거 점을 변환하는 것은 비강체 pose graph 최적화의 정확한 보정이 아니다.** 보정된 keyframe trajectory와 연결할 수 없는 경우 그 한계를 기록하고 재관측으로 갱신한다. 촬영 원본·당시 metadata는 보존하고 최종 좌표는 별도 결과로 관리한다.

`/slam_toolbox/serialize_map`으로 posegraph도 종료 시 비동기로 저장하면 재분석에 유용하다. 저장 응답 지연 때문에 600초 종료·정지 처리가 늦어지면 안 된다.

강의의 출발점 재방문/급회전 억제 원리를 적용한 loop closure 경유를 비교할 수 있다. 다만 10분 과제에서 무조건 한 바퀴 추가하면 손해일 수 있어 지도 품질과 시간 잔여를 보고 선택한다. 벽을 사후 직각으로 강제하는 방식은 실제 센서/pose 오류 해결을 대신하지 않는다.

### D. 시간을 줄일 후보: 탐색 도착과 촬영 도착의 방향 조건 분리

근거: Nav2 4~8·13~19쪽의 planner/controller/goal pose 분리에서 도출한 프로젝트 적용안. 강의가 특정 허용오차 값을 처방한 것은 아니다.

현재 `nav2.yaml`의 단일 goal checker는 xy 0.08m, yaw 0.025rad(약 1.43도)다. 모든 frontier·camera view·marker_front 목표에 같은 조건이 적용된다. 촬영 정확도를 위해 설정한 정렬이 일반 이동에서도 쓰인다.

적용안: 이동·관측·촬영 목표를 구별한다. frontier 이동은 위치 중심의 완화된 도착 조건, camera view는 시야 확보에 필요한 방향 조건, marker_front는 기존 엄격 조건을 사용한다. 일반 이동 yaw 0.1~0.2rad는 비교 실험의 출발 후보이며 확정값이 아니다. camera view 완료는 실제 영상 수신/시야 조건으로 확인한다. 정면 RGB 저장의 거리·정면각·정지 조건은 유지한다.

구현은 단순히 전역 yaw 값을 바꾸기보다 goal checker 선택을 전달하는 BT/FollowPath 구조 또는 명시적인 단계 전환을 검토한다. 진행 중 서버 파라미터를 다른 목표와 경합하도록 바꾸지 않는다.

검증: 목표 도착 직전 정렬 시간, 총 회전량·정지시간, 완주시간, 정면 촬영 성공률을 같은 seed에서 비교한다. 현재 정렬이 시간의 얼마를 차지하는지는 아직 별도 계측하지 않았으므로 절감률을 단정하지 않는다.

### E. 카메라가 실제 확인한 구역을 바탕으로 재관측 계획

근거: Lec16 8·11·18·22쪽의 active 관측·belief 원리에서 확장한 제안. 강의에 frontier/NBV 탐색의 완성 코드나 마커 확률 지도가 제공된 것은 아니다.

현재 `search_views.py`는 2D 지도에서 2.5m/65도 시야의 첫 장애물 표면과 거리로 후보 점수를 매긴다. `explorer.finished()`는 도착 목표 pose, 성공 회전의 보간 pose로 observed_surfaces를 갱신한다. 카메라 프레임이 실제 처리됐는지·작은 마커를 읽을 해상도였는지는 이 coverage 갱신 조건에 없다. 또한 unconfirmed cue는 3초가 지나면 탐색 목록에서 빠진다. 매핑 중 멀리 본 목표를 나중에 활용하지 못할 가능성이 있다.

적용안: 영상 처리 시각과 실제 camera pose에 연결된 관측 이력을 쌓고, TF 만료·깊이 불량·너무 비스듬한 시야는 관측 완료로 확정하지 않는다. 2D 가시성은 후보 생성용으로 유지하고 보지 못한 장애물 뒷면/작은 마커 가능 구역을 우선 재방문한다. 일관되게 반복 검출된 미확정 cue는 confidence·age·재관측 비용으로 관리해 매핑 후 탐색에서 활용한다. 오래된 cue는 바로 확정하지 않고 다시 확인한다.

검증: 랜덤 배치에서 실제 표면 관측률, 첫 발견까지 시간, 작은 마커·장애물 반대면 누락률, 같은 구역 재방문 비율을 비교한다.

### F. MPPI는 별도 비교 후보

근거: Nav2 6~8쪽. 강의 예시는 MPPI에서 매 20Hz, 2000개 후보, 56×0.05초 예측을 설명한다. 현재 프로젝트는 RPP 10Hz와 SmacPlanner2D다.

MPPI는 여러 속도 궤적을 local costmap·path·goal 비용으로 평가하므로 복잡한 장애물 주변의 우회/회전 동작을 개선할 후보다. 다만 노트북에서 Gazebo·SLAM·검출·녹화까지 함께 실행하므로 연산 부하와 제어 deadline을 재야 한다. 설정 교체만으로 빨라지거나 작은 마커를 더 잘 발견한다고 보장할 수 없다. 전역 경로와 주행 제어를 바꿔도 카메라가 어디를 볼지 정하는 문제가 자동 해결되지는 않는다.

기존 RPP를 기준으로 같은 배치·속도 상한·탐색 정책에서 MPPI만 바꿔 비교한다. 강의의 2000×56·20Hz 수치를 그대로 강제하지 않고 deadline과 CPU 여유를 보고 조절한다. MPPI 지원 파라미터와 설치된 Jazzy 플러그인 구성을 구현 시 확인한다.

NavFn/Dijkstra로 전역 planner를 되돌리거나 `allow_unknown=true`로 변경하는 것도 우선순위가 낮다. 현재는 알려진 안전 셀의 frontier stand-off를 고르고 unknown 통과를 막는 일관된 설계다. 강의의 unknown 통과 허용 예시를 그대로 복사할 필요가 없다.

## 4. 매핑 후 AMCL 전환 여부

SLAM 9쪽은 저장 지도 + AMCL 사용 시 SLAM을 종료하도록 설명한다. 현재 두 단계 구조는 유지하되 당장 AMCL을 추가 실행하지 않는 편이 낫다. 지도 성장/보정 중 두 노드가 map→odom을 동시에 발행하면 안 된다.

엄밀한 고정 지도 탐색이 필요해지면 정지 → snapshot/posegraph 저장 → SLAM의 TF 발행 종료 확인 → map_server/AMCL 준비 → 같은 map 좌표계의 현재 pose/covariance 초기화 → localization 안정 확인 → Nav2 목표 재개 순서를 구현해야 한다. 지도 원점은 과제 시작점으로 유지한다. 새 랜덤 환경에는 예전 장애물 지도를 재사용하지 않는다. 초기 위치 지정을 시연 중 사용자가 수동으로 하도록 만드는 것도 피한다.

sync SLAM은 SLAM 6·11쪽의 비교 후보다. 모든 scan 처리는 고품질 지도에 도움이 될 수 있지만 처리량을 못 따라가면 지연된다. sync로 바꾸는 것 자체가 격자 해상도를 올리지는 않는다. 현재 resolution=0.05m와 별개의 선택이다. 먼저 지연과 지도 오차를 측정한다.

## 5. 과제 기준과 사용자 추가 요구

과제 2~4·8쪽은 600초 내 목표 3개의 접근·ID 인식·위치 표시와 지도/목록 제출을 요구한다. 정면 RGB 캡처는 사용자가 추가한 요구라 계속 유지해야 한다. 평가용 발견 시각과 촬영 완료 시각은 분리 기록하면 탐색 성능과 촬영 비용을 각각 평가할 수 있다. 이를 이유로 `require_captures`를 임의로 끄지 않는다.

마커를 occupancy grid에 검은 장애물로 그려 넣으면 경로 계획용 지도가 변한다. 현재처럼 RViz MarkerArray와 ID/좌표 파일로 표현하고, 발표용 합성 지도 이미지는 별도 출력하는 구성이 적절하다.

## 6. 후속 실험 제안

현재 마지막 기록은 `ex031_r`, 고정 seed 1277090002에서 504.09초·3/3 촬영, 약 98.60m다. 이는 한 배치의 성공 기록이며 일반화 성능은 아니다. 다음 실제 실행부터 `ex032_r`로 이어가고, 검토 문서 작성에는 실험 번호를 소비하지 않는다.

1. 실기 준비 진단과 baseline 계측 추가. 총 주행·회전·정렬·촬영·재시도 시간, TF 누락률, 관측 품질을 측정한다.
2. 정렬 조건 분리만 적용하여 기존 seed와 사전 고정한 여러 seed로 비교한다.
3. 마커 uncertainty/재초기화·SLAM 보정 대응을 추가하고 동일 배치에서 위치 정확도와 회복을 비교한다.
4. 실제 카메라 관측 이력과 장기 cue 활용을 비교한다.
5. 탐색 정책을 고정하고 RPP/MPPI를 별도 비교한다.

새 랜덤 배치는 최소 여러 seed를 사전에 고정해 실패도 보존한다. 목표 3개 발견률·3개 촬영률·600초 초과율·위치오차·충돌·수동 개입을 함께 보고한다. 성공한 실행의 시간만 평균내지 않고 미완주도 함께 보고한다. 정답 SDF/JSON은 사후 평가 전용으로 두고 planner/detector 입력에 쓰지 않는다. 배치별 목표 크기·가림·통로 조건과 CPU/실시간율을 기록한다.

## 7. 변경 지점 지도

| 변경 | 주요 파일/함수 |
|---|---|
| 실기 준비/센서 진단 | 새 scripts/check_robot_ready.py, README 실기 절차, launch/stack.launch.py |
| 관측 공분산·gate·재초기화 | osp_exploration/core.py:LandmarkTrack, marker_detector.py:process_images/publish |
| 관측 원본·보정 이력/최종 좌표 분리 | marker_detector.py, mission.py:on_markers/save |
| posegraph 저장·단계 전환 | mission.py:on_phase/finish, launch/stack.launch.py |
| 도착 조건 분리 | config/nav2.yaml, explorer.py:navigate, 선택용 BT/FollowPath 구성 |
| 실제 카메라 coverage/장기 cue | search_views.py, explorer.py:on_detections/finished, marker_detector.py |
| MPPI 대조군 | 별도 nav2 설정과 선택 인자, 기존 RPP 설정 보존 |
