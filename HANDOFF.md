# WakeupSir 인수인계 프롬프트

아래 내용을 바탕으로 WakeupSir 개발을 이어받아 줘. 먼저 로컬 프로젝트의 `git status`, `README.md`, `platformio.ini`, `src/main.cpp`, `src/yolo26/preview.cpp`를 확인하고, 사용자가 요청한 다음 단계부터 진행해 줘. 이 문서에 적힌 실기 측정값은 이전 작업의 결과다. 현재 장치에서 다시 확인한 결과와 구분해 줘.

## 목표와 개발 환경

- WakeupSir는 ESP32-S3 카메라로 사용자의 침대 이탈을 감지하는 지능형 알람시계다. 최종 목표는 LCD 시계, 알람 및 기상 데드라인, 스피커, 물리 스위치 스누즈, 온디바이스 기상 판정이다. Wi-Fi 시간 동기화, 비휘발성 설정, 사용자 기상 이유 음성 재생, iOS 연동은 후속 범위다.
- 개발 환경은 macOS, VS Code, PlatformIO, Arduino C/C++다. 보드는 ESP32-S3 N16R8이며 16 MB Flash와 8 MB OPI PSRAM을 확인했다. PlatformIO의 `esp32-s3-devkitc-1`은 빌드 설정이고, 실제 보드 제조사와 PCB 리비전은 미확인이다.
- 로컬 프로젝트는 `/Users/aoiybook/Documents/PlatformIO/Projects/WakeupSir`에 있다. GitHub의 `tamiya215/WakeupSir`는 비공개이며 `main` 브랜치를 사용한다. 다른 컴퓨터에서는 접근 권한이 있는 계정으로 받아야 한다.
- 마지막으로 확인한 시리얼 포트는 `/dev/cu.usbmodem5D2F0134341`, 모니터 속도는 115200이다. 업로드 전에 포트를 다시 확인한다. PlatformIO CLI가 PATH에 없다면 이 Mac의 `~/.platformio/penv/bin/pio`를 사용할 수 있다.

## 하드웨어와 배선

| 부품 | 연결과 확인 사항 |
| --- | --- |
| OV3660 카메라 | 160° 광각 사양, 75 mm FPC. 센서 ID `0x3660`과 JPEG 캡처를 확인했다. XCLK 15, SIOD 4, SIOC 5, VSYNC 6, HREF 7, PCLK 13, D0~D7 순서대로 11/9/8/10/12/18/17/16. PWDN과 RESET은 펌웨어에서 `-1`이다. |
| LCD 1602 + PCF8574T | SDA GPIO21, SCL GPIO47. 3.3 V 단독 시험에서 주소 `0x27` 응답과 두 줄 문자열 표시를 확인했다. |
| NS4168 앰프 + 스피커 | BCLK GPIO42, LRC GPIO41, DIN GPIO1, 스피커는 SPK+와 SPK− 사이에 연결했다. 앰프 전원 극성을 바로잡은 뒤 3.3 V 단독 시험에서 자동 시험음 3회가 들렸다. 스피커의 정격은 미확인이다. |
| 기계식 키보드 스위치 | GPIO14와 GND 사이에 연결한다. 내부 풀업, 누를 때 LOW, 디바운싱을 실기에서 확인했다. |
| 전원 및 microSD | 보드는 Mac의 USB-C로 구동했다. 3.3 V와 5 V 레일은 분리하고 GND를 공유하는 구성이다. ESP32 GPIO에 5 V를 직접 인가하지 않는다. 내장 microSD 슬롯은 미사용이고 미검증이다. |
| 비전 테스트용 스탠드 (CAD) | `cad/vision_test_stand/`에 ESP32-S3 + OV3660만 고정해 비전 테스트·사진 촬영을 하기 위한 임시 스탠드 SolidWorks 원본 및 3D 프린팅 STL(`스탠드 받침`, `테스트용 스탠드`)을 보관했다. 최종 알람시계 외형 모델링은 별도 예정. |

주변장치는 개별 시험을 통과했다. 카메라, LCD, 앰프, 스위치의 통합 동작과 최신 물리적 연결 상태는 다시 확인해야 한다. 배선 변경이 필요하면 어떤 선을 어디에 연결할지 사용자에게 구체적으로 안내한다.

## 마지막으로 검증한 펌웨어

- 마지막 업로드는 `wakeupsir-yolo11n-optimized-640`이다. ESP-IDF 6.1.1, ESP-DL 3.3.17, 64 KiB 데이터 캐시, 공식 YOLO11n 640×640 INT8 모델(`models/coco_detect_yolo11n_s8_v1.espdl`)을 사용한다. 640 모델은 가중치와 활성화값이 8 MiB PSRAM에 함께 들어가지 않아 가중치를 Flash에 두고 실행하며, 모델 로드 후 남은 PSRAM은 약 3.45 MiB(3,620,948 bytes)다.
- 이전 320 최적화 환경(`wakeupsir-yolo11n-optimized`, YOLO11n 320×320 INT8)에서는 모델 실행 798 ms, Wi-Fi 요청부터 결과 수신까지 1.30초로 측정했다. 비교용 Arduino 환경(`wakeupsir-yolo11n`, `wakeupsir-yolo26`)도 유지돼 있다. 모델 파일, 출처, SHA-256은 `models/README.md`에 있다.
- `wakeupsir-yolo11n-optimized-640` 실기 부팅 측정값:
  - 부팅부터 Wi-Fi AP 및 웹 서버 준비까지 **약 3.7초** (카메라 워밍업을 1초로 단축했고, 간헐적 부팅 첫 JPEG 디코딩 실패로 Wi-Fi가 꺼지는 문제를 막기 위해 부팅 시험 추론을 생략했다).
  - OV3660 640×480 JPEG 캡처: **24.8~27.0 FPS** (실기 1초/5초 시험에서 0 failed).
  - YOLO11n 640 1회 추론: **약 3.93초 (3,932 ms)**.
- 로컬 AP는 `WakeupSir-YOLO11n-Opt`, 웹 주소는 `http://192.168.4.1/`이다. Git에서 제외된 로컬 `sdkconfig.wakeupsir-yolo11n-optimized*`에 AP 비밀번호를 넣어 테스트한다. 비밀번호나 Wi-Fi 계정은 저장소에 넣지 않는다.
- `/stream`은 포트 81의 MJPEG, `/fps`는 포트 80의 FPS 표시용이다. 웹 **객체 인식** 버튼이 `/detect?series=1`을 호출하면 스트리밍을 잠시 멈추고 5장 다중 프레임 보정을 실행한다.
  - **1단계 (촬영)**: 0.5초 간격으로 최신 프레임 **5장(총 2초)**을 PSRAM에 연속 저장한다.
  - **2단계 (추론 및 조기 확정)**: 저장된 5장을 차례로 640 모델로 추론한다(일부 프레임 JPEG 디코딩 실패 시 해당 프레임만 건너뛰고 진행). `person`과 `bed` 박스를 프레임 간 IoU ≥ 0.35 기준으로 가중 평균 병합하고, 2장 이상 검출된 객체를 확정(굵은 실선), 1장 검출을 후보(점선)로 웹 화면에 표시한다. **`person`과 `bed` 둘 다 결론(2장 이상 확정 또는 3장 연속 미검출)이 나면 나머지 추론을 생략하는 조기 확정(Early Exit)**이 적용돼 있으며, 상태 줄에 실제 추론 장수(예: `조기 확정(2/5장)`)를 표시한다.
  - 웹 화면 상단에 **사진 저장** 버튼(`/image`)을 추가해 박스 없는 원본 640×480 JPEG(`wakeupsir-YYYYMMDD-HHMMSS.jpg`)를 바로 다운로드할 수 있다(향후 내 방 데이터셋 수집용).
  - 640 모델 5장 전체 추론 시 약 22초(촬영 2초 + 추론 ~20초), 조기 확정 시 평소 2~3장 추론으로 약 10~14초 수준이다.
- USB 유선 영상 스트리밍은 ESP-IDF 환경에서 시도했으나 콘솔/드라이버 구성 변경 시 부팅 ROM 로그 이후 USB 출력이 멈추는 문제가 있어 보류·원복하고 Wi-Fi AP 방식으로 유지하기로 했다.

## 코드와 재현 방법

| 파일 또는 환경 | 역할 |
| --- | --- |
| `platformio.ini` | 기본 `wakeupsir`는 VGA 카메라. 최적화된 ESP-IDF 환경은 `wakeupsir-yolo11n-optimized`(320)와 `wakeupsir-yolo11n-optimized-640`(640)이다. 별도로 `wakeupsir-usb`, `wakeupsir-yolo26`, `wakeupsir-yolo11n`, `wakeupsir-button`, `wakeupsir-lcd`, `wakeupsir-speaker`가 있다. |
| `src/main.cpp` | 보드와 PSRAM 검사, 카메라 초기화(1초 워밍업), MJPEG 스트림, 로컬 Wi-Fi AP와 HTTP 라우트. |
| `src/yolo26/preview.cpp`, `preview.hpp` | YOLO26과 YOLO11n(320/640) 공용. JPEG 디코딩, 추론, 0.5초 간격 5장 버스트 촬영 및 프레임 간 IoU 병합·투표(`/detect?series=1`), 웹 화면이 있다. |
| `src/yolo26/model.S`, `src/yolo26/kernels/` | 환경별 공식 모델을 펌웨어에 포함하고, Arduino 번들 ESP-DL에 빠진 커널을 보완한다. |
| `src/peripheral_test.cpp`, `tools/usb_preview.py` | 주변장치 개별 시험 펌웨어와 Arduino USB 미리보기 도구. |

```sh
pio run -e wakeupsir-yolo11n-optimized-640
pio run -e wakeupsir-yolo11n-optimized-640 -t upload --upload-port /dev/cu.usbmodem5D2F0134341
pio device monitor --port /dev/cu.usbmodem5D2F0134341 --baud 115200
```

마지막 변경 후 `wakeupsir-yolo11n-optimized-640` 빌드, 실기 업로드, 부팅 로그, Wi-Fi 5장 버스트 검출을 검증했다. 포트 접근이 겹치면 시리얼 모니터를 닫고 업로드한다.

## 다음 개발 방향

사용자는 사람과 침대만 필요할 것 같다고 말했다. 알람시계는 위치나 각도가 바뀔 수 있으므로 고정 침대 영역 대신 현재 카메라 화면에서 침대 위치를 자동으로 찾는 방향이 맞다. 기상 판정은 아직 구현하지 않았다.

1. **2종(`person`, `bed`) 전용 모델 v1 파인튜닝 및 `.espdl` 변환 완료 (데스크탑 RTX 3070, 맥북 실기에서 일반 사람 검출 저하 확인)**:
   - 데스크탑(Windows + RTX 3070)의 `training/` 파이프라인으로 COCO 2017(`bed` 포함 + 여유 `person`: train 4,082 / val 199) + Roboflow `lying-in-bed` v4(train 1,377 / val 196, `yolo11l.pt`로 `bed` 989박스 오토 라벨링)를 합쳐 총 **train 5,459장 / val 395장** 데이터셋(`0: person`, `1: bed`)을 구성해 YOLO11n 640×640 60에폭 파인튜닝을 완료했다.
   - 검증 지표 (`best.pt`): **전체 `mAP50 = 0.811` / `mAP50-95 = 0.619`** (`person mAP50 = 0.775`, `bed mAP50 = 0.847`).
   - `esp-ppq 1.3.16`으로 ESP32-S3 INT8 `.espdl` 2종을 생성하고 펌웨어 환경(`WAKEUPSIR_TWO_CLASS`)을 추가했다. 아래 환경에서 실시한 맥북 실기는 문서 마지막 절에 기록했다.
     - `wakeupsir-v1-640` (`models/wakeupsir_yolo11n_640_s8_v1.espdl`, 640×640 INT8)
     - `wakeupsir-v1-416` (`models/wakeupsir_yolo11n_416_s8_v1.espdl`, 416×416 INT8)
   - 맥북에서 바로 비교 테스트 명령:
     ```sh
     pio run -e wakeupsir-v1-640 -t upload --upload-port /dev/cu.usbmodem5D2F0134341
     pio run -e wakeupsir-v1-416 -t upload --upload-port /dev/cu.usbmodem5D2F0134341
     ```
   - 실기 테스트 후 웹 **사진 저장** 버튼으로 모은 실제 OV3660 내 방 사진(50~150장)을 추가해 v2 파인튜닝으로 확장할 수 있다.
2. **기상 판정 로직**: 현재 화면에서 안정적으로 찾은 침대와 사람 박스의 위치/겹침을 비교한다. 알람시계를 움직이면 새 화면에서 침대 위치를 다시 찾고, 침대가 화면 밖에 있거나 검출이 불안정한 동안은 기상 판정을 보류한다. 사람이 침대 밖에서 연속으로 확인될 때 기상으로 판정하는 기준은 실기 시험으로 정한다.
3. **주변장치 통합**: 검증된 LCD 1602, NS4168 스피커, GPIO14 물리 스위치를 알람·스누즈·기상 판정 흐름에 통합한다. 최종 알람 연동 시 자동으로 촬영·추론하되 웹 영상 송출은 디버그 용도로만 사용할 수 있다.

한 단계씩 빌드, 업로드, 시리얼 로그, 실기 결과를 확인해 줘. 캡처 FPS, 모델 추론 지연, 캡처부터 검출 결과까지 걸린 시간, 실제 대상 검출 여부를 따로 기록해 줘. 물리 연결 상태와 실기 결과는 확인한 범위에서 보고해 줘.

## WakeupSir v1.1 모델 재학습

Windows RTX 3070에서 COCO 일반 사람 이미지 3,600장을 포함해 재학습 데이터 8,522장을 구성했다. Roboflow는 원본 사진의 파생본이 분할 사이에 겹치지 않도록 다시 나눴고, COCO와 합친 별도 테스트는 399장이다. v1 맥북 실기에서는 공식 COCO 모델과 비교해 사람을 자주 놓쳤다. 같은 기준으로 평가한 FP32 비교와 기존 INT8 출력 스케일은 [모델 보고서](models/WAKEUPSIR_V1_MODEL_REPORT.md#10-v1-실기-후속-분석과-v11-재학습)에 기록했다.

검증은 해상도별로 진행한다. 먼저 공식 `yolo11n.pt`와 일반 사람, 누운 사람, 침대 검출을 비교한다. 이 FP32 게이트를 통과한 모델에 대해 ESP-PPQ `TorchExecutor`의 INT8 검출, Graphwise 오차, 출력 exponent와 INT8 NHWC 규격을 평가한다. 데스크탑 학습 결과는 `training/runs`에 보관한다. 맥북의 ESP32-S3에서 빌드, 플래시, 실제 OV3660 영상 검증을 수행한다.

### v2 416 배포 후보와 맥북 검증

학습 설정, 공식·v1 대비 검출 지표, 양자화 재현 명령은 [v2 학습 및 검증 보고서](models/WAKEUPSIR_V2_TRAINING_REPORT.md)에 있다.

`models/wakeupsir_yolo11n_416_s8_v2.espdl`은 FP32와 ESP-PPQ INT8 시뮬레이션을 모두 통과했다. INT8 테스트 재현율은 일반 사람 61.4%, 누운 사람 94.3%, 침대 64.6%였다. 640은 FP32 게이트를 통과했으나 INT8에서 누운 사람 검출이 147/175건에서 111/175건으로 떨어져 배포를 보류했다.

맥북에서 `pio run -e wakeupsir-v2-416`로 빌드하고, 연결 포트를 확인한 후 `pio run -e wakeupsir-v2-416 -t upload --upload-port /dev/cu.usbmodem5D2F0134341`로 플래시한다. 시리얼에 `WakeupSir v2 416`이 표시되면 빈 침대, 누운 사람, 침대 밖 사람과 어두운 영상에서 검출률과 추론 시간, PSRAM을 기록한다. [모델 검증 결과](models/WAKEUPSIR_V1_MODEL_REPORT.md#416-int8-게이트-통과)
