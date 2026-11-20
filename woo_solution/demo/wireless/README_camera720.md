# OAK-D 유선 RGB-D 정지 점검

## 유선 카메라: 2026-11-19 현장 판정

| 정지 상태의 구성 | RGB / 깊이 | 판정 근거 |
|---|---:|---|
| 720p 원본 RGB-D, IR 끔 | 2.6 / 2.8 Hz | FAIL: 유선 지연 약 2.4초 |
| 360p 원본 RGB-D, IR 끔 | 6.0 / 6.0 Hz | PASS: 대체 프로필, 정확 쌍 180/180 |
| 720p MJPEG Q80 + 원본 깊이, 브리지 + 208 KiB | 5.52 / 2.17 Hz | FAIL: 300초간 정확 쌍 633/1657(38.2%), 깊이 최대 간격 3.50초 |
| 같은 구성, 브리지 + 4 MiB | 6.00 / 6.00 Hz | PASS: 300초간 1800/1800쌍, 최대 간격 RGB 222 / 깊이 198 ms, scan 7.75 / odom 20 Hz |
| IR 200 또는 800 mA | 사용 금지 | Pi USB 과전류와 LiDAR 연결 끊김. 점 투사기·플러드 모두 0 mA 유지 |

1. Parallels **Devices → USB**에서 USB LAN을 VM에서 분리하고 자동 연결 대상을 **Mac**으로 지정한다. VM에 직접 넘기면 `r8152`가 `-71` 오류로 두 번 멈췄다.
2. **VM 구성 → Network**에서 두 번째 어댑터를 **Bridged: <USB LAN adapter>**로 추가한다. 인터넷용 Shared NIC는 그대로 둔다. VM에서 `ip -br link`로 새 NIC 이름을 확인한다.
3. 새 노트북은 번들에서 `bash install_laptop.sh --wired <NIC>`로 설치한다. **기존 운영 VM에서는 실행 금지**(`~/tb4_demo/demo`를 교체한다). `tb4-wired`는 새 NIC에 `192.168.185.5/24`, `ipv4.never-default yes`, 경로 `224.0.0.0/4`를 사용해야 한다. 기존 프로필이 다른 NIC를 가리키면 현장에서 `sudo nmcli con mod tb4-wired connection.interface-name <NIC> ipv4.method manual ipv4.addresses 192.168.185.5/24 ipv4.never-default yes ipv4.routes 224.0.0.0/4` 후 `sudo nmcli con up tb4-wired`로 활성화한다. `rmem_default`와 `rmem_max` 모두 4194304 B 이상이어야 한다. `--uninstall-wired`는 이 sysctl 영구 설정 파일만 제거하며 현재 값과 NM 프로필은 유지한다.
4. 다음 현장 세션에서 로봇을 정지시킨 채 `demo`에서 `TB4_WIRED=1 bash wireless/session.bash camera-720` 후 `TB4_WIRED=1 bash wireless/session.bash wired-check 300`을 실행한다. 하나라도 FAIL이면 주행하지 않는다. `wired-check --dry-run`은 노트북만 검사하므로 센서 PASS가 아니다. 마지막 현장 상태는 사용자 유닛 안의 기본 미리보기 프로필이며, 재부팅하면 기본 컨테이너가 복구된다.

720p 프로필은 OAK-D에서 RGB를 MJPEG 품질 80으로 압축한다. 프레임당 약 104–162 kB이며 RGB는 `/oakd/rgb/image_raw/compressed`로만 나온다. 정렬된 1280×720 깊이는 `/oakd/stereo/image_raw`에서 `16UC1`로 받는다. 브리지 시험 전 초기 MJPEG 측정 중 한 번은 `/scan`이 0건이었으므로 전체 유선 점검 기준으로는 FAIL이다.

## 카메라 장애와 무선 준비

카메라 프로필 변경·복구는 단일 `oakd_container` 프로세스가 있을 때만 실행한다. 기존 카메라의 `stop_camera` 서비스가 정지를 승인해야 구성 요소를 내리고 다시 올린다. ROS 검색이 실패하거나 프로세스가 없거나 둘 이상이면 자동으로 새 컨테이너를 만들지 않고 오류를 반환한다. 서로 다른 두 카메라 운영 명령도 동시에 실행하지 않는다. 프로세스가 죽었다면 정지 상태에서 기본 로봇 bringup을 점검·복구하고 컨테이너가 하나인지 확인한 뒤 다시 시도한다. 이 변경은 관찰된 SIGSEGV의 근본 원인을 입증하거나 재발 방지를 보장하지 않는다.

무선에서는 `session.bash up`과 720p 프로필 준비 후 `mission-improved` 또는 `mission-improved-dev`를 사용한다. 두 명령은 같은 0.30 m/s 개선 탐색 프로필과 0.175 m inflation(로봇 반경과 같음)을 사용하며 `-dev`에만 유리 보호가 추가된다. RGB-D 전송을 15초 확인하고 실패하면 임무를 준비하지 않는다. 유리 보호 모드도 바로 출발하고, 지도 정합이 되면 그때 가상벽을 넣는다. 준비 후에도 별도 `go`가 필요하다. 이 변경 조합의 실기 주행은 검증되지 않았다.

## IR 사용 금지

점 투사기와 플러드라이트를 모두 **0 mA**로 유지한다. 점 투사기를 800 mA와 200 mA로 켰을 때 모두 Pi USB 과전류가 발생했다. OAK-D 연결이 끊기고 LiDAR의 CP2102가 재인식됐다. LiDAR는 재시작으로 복구되지 않아 로봇 전원 재시작이 필요했다. 0 mA 측정에서는 과전류가 없었다.

## 유선 점검과 360p 대체 절차

IR 비활성화와 `wired-check`가 적용된 운영 Ubuntu에서, 로봇을 정지시킨 채 LAN 케이블을 연결한다. `demo/wireless`에서 IR이 꺼진 720p MJPEG 프로필을 로드하고 점검한다. `wired-check`에는 **`TB4_WIRED=1`이 필수**다.

```bash
TB4_WIRED=1 bash session.bash camera-720 &&
  TB4_WIRED=1 bash session.bash wired-check 300
```

유선 점검은 Fast DDS와 ROS 도메인 0을 사용한다. `CYCLONEDDS_URI`를 해제하고 `ROS_STATIC_PEERS=192.168.185.3`으로 로봇을 찾는다. 다음 기준을 모두 충족해야 PASS다.

- RGB와 깊이 각각 5.5 Hz 이상, 최대 수신 간격 0.5초 이하, 수신 지연 p90 0.4초 이하
- RGB와 깊이의 타임스탬프 정확 일치율 95% 이상. 분모는 두 스트림 중 더 많이 수신한 프레임 수다.
- `/scan` 7 Hz 이상, `/odom` 18 Hz 이상
- 카메라 프로필 로드 시점부터 로봇의 `journalctl -k`에 기록된 USB 과전류 0건

720p에서 FAIL이면 IR이 꺼진 640×360 원본 RGB-D 프로필로 내려 같은 점검을 반복한다. 360p도 FAIL이면 주행을 시작하지 않는다.

```bash
TB4_WIRED=1 bash session.bash camera-360 &&
  TB4_WIRED=1 bash session.bash wired-check 300 --raw-360
```

720p의 깊이 유효 픽셀 비율과 프레임 간 깊이 차이를 보려면 같은 유선 DDS 환경을 설정한 셸에서 `TB4_ROBOT_ADDR=192.168.185.3 python3 camera_check.py 30 --depth-transport raw`를 실행한다. 브리지에서 깊이를 검사할 때는 기본값인 `compressedDepth`를 사용한다.
