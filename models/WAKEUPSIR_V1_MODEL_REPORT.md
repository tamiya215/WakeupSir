# WakeupSir v1 파인튜닝 모델 기술 보고서

> 작성일: 2026-12-21  
> 대상 보드: ESP32-S3 N16R8 (16 MB Flash, 8 MB OPI PSRAM, OV3660 160° 카메라)  
> 모델 버전: **WakeupSir v1 (`0: person`, `1: bed` 2클래스 전용 YOLO11n)**

---

## 1. 개요 및 파인튜닝 목적

기존 WakeupSir 펌웨어는 Espressif 공식 **COCO 80클래스 YOLO11n** 모델(`coco_detect_yolo11n_s8_v1.espdl`)에서 `person`(0번)과 `bed`(59번)만 필터링해 사용했다. 이 방식은 다음과 같은 한계가 있었다.

- 80개 일반 사물(차량, 동물, 야외 배경 등)을 모두 구분하도록 학습되어 **이불을 덮고 누워 있는 사람**을 놓치는 경우가 많음
- INT8 양자화 캘리브레이션이 일반 COCO 분포 기준이라 침실/침대 환경에 최적화되어 있지 않음
- 640×640 1회 추론 시간이 약 3.93초로 5장 버스트 시 대기 시간이 길며, 320×320은 속도는 빠르지만 정확도가 떨어짐

이를 해결하기 위해 데스크탑 GPU(RTX 3070)에서 **`person`과 `bed` 2종에 특화된 YOLO11n 모델**을 파인튜닝하고, ESP32-S3에서 정확도와 속도를 비교할 수 있도록 **640×640** 및 **416×416** 두 가지 INT8 `.espdl` 모델을 생성했다.

---

## 2. 학습 환경

| 항목 | 사양 / 버전 |
| :--- | :--- |
| OS / 장치 | Windows (데스크탑, 학습·양자화 전담) |
| GPU | NVIDIA GeForce RTX 3070 (8,192 MiB VRAM, Driver 610.88 / CUDA 13.3 지원) |
| Python / 패키지 관리 | CPython 3.11.15 (`uv 0.10.9`, `training/.venv`) |
| PyTorch / Torchvision | `2.14.1+cu126` / `0.29.1+cu126` |
| Ultralytics | `8.4.250` |
| ESP-PPQ | `1.3.16` |
| ONNX / ONNXSim | `1.19.1` / `0.8.1` |

---

## 3. 데이터셋 구성 (`wakeupsir_v1`)

### 3.1 클래스 정의
- `0`: `person` (서 있거나 앉아 있는 일반 사람 + 침대에 누워 있거나 이불 덮은 사람)
- `1`: `bed` (빈 침대 및 사람이 누워 있는 침대)

### 3.2 출처별 상세 통계

| 구분 | 출처 | 이미지 수 | `person+bed` | `bed`만 (빈 침대) | `person`만 | `person` 박스 | `bed` 박스 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train** | COCO 2017 선별 | 4,082 | 1,278 | 2,404 | 400 | 3,628 | 4,192 |
| **Train** | Roboflow `lying-in-bed` v4 | 1,377 | 866 | 0 | 511 | 1,377 | 872 |
| **Train 합계** | | **5,459** | **2,144** | **2,404** | **911** | **5,005** | **5,064** |
| **Val** | COCO 2017 선별 | 199 | 55 | 94 | 50 | 277 | 163 |
| **Val** | Roboflow (`valid`+`test`) | 196 | 116 | 0 | 80 | 197 | 117 |
| **Val 합계** | | **395** | **171** | **94** | **130** | **474** | **280** |

### 3.3 전처리 및 설계 의도
1. **COCO 2017 선별 (`training/scripts/download_coco_bed_person.py`)**
   - `instances_train2017.json` / `instances_val2017.json`에서 `bed`(COCO ID 65)가 포함된 모든 이미지를 선별 다운로드하고 `person`(ID 1)과 `bed`(ID 65) 라벨만 유지(`iscrowd=1` 제외).
   - 침대 밖으로 일어나 서 있거나 앉아 있는 사람도 안정적으로 인식하도록 `person` 단독 이미지를 `train` 400장 / `val` 50장 추가 샘플링.
2. **Roboflow `lying-in-bed` v4 통합 및 오토 라벨링 (`training/scripts/prepare_dataset.py`)**
   - 출처: [lying-glihm/lying-in-bed v4](https://universe.roboflow.com/lying-glihm/lying-in-bed/dataset/4) (CC BY 4.0, 총 1,573장, 원본 클래스 `['Lying']`).
   - 원본 `Lying` 라벨을 모두 `0: person`으로 변환.
   - 원본에 `bed` 라벨이 없어 그대로 합치면 침대 검출 성능이 저하되는 문제를 막기 위해, 사전학습된 `yolo11l.pt`(`conf ≥ 0.30`, COCO class 59)로 침대 박스를 자동 검출해 총 **989개 `bed` 박스**(`train` 872 + `val` 117)를 보강.
3. **데이터 균형**
   - `train` 기준 `person` 5,005박스 vs `bed` 5,064박스로 거의 **1:1 균형**을 유지.
   - WakeupSir 기상 판정의 핵심 시나리오인 **빈 침대(2,404장)**, **침대+사람(2,144장)**, **사람 단독(911장)**이 고르게 포함됨.

---

## 4. 모델 구조 및 학습 설정

- **베이스 모델**: 공식 `yolo11n.pt` (2,590,230 params / fused 101 layers, 2,597,294 params, 6.4 GFLOPs)
- **가중치 전이**: Ultralytics `cls_remap=True`를 통해 기존 COCO 80클래스 분류 헤드 중 `person`, `bed` 행을 2클래스 헤드로 자동 매핑 (`499/499` 레이어 전이)
- **주요 하이퍼파라미터** (`training/scripts/train_yolo11n.py`):
  - `epochs`: 60 (`patience=15`, `close_mosaic=10`으로 51에폭부터 모자이크 비활성화)
  - `imgsz`: 640, `batch`: 16, `amp`: True, `optimizer`: auto, `lr0`: 0.01, `lrf`: 0.01
  - **데이터 증강**: 침실 조명 변화와 160° 광각 기울기를 고려해 `hsv_v=0.4`, `hsv_s=0.5`, `hsv_h=0.015`, `degrees=10.0`, `fliplr=0.5`, `mosaic=1.0`, `erasing=0.4` 적용
- **학습 소요 시간**: 총 48분 56초 (RTX 3070, VRAM ~2.93 GB 사용)

---

## 5. 학습 결과 및 검증 지표

### 5.1 에폭별 검증 추이 (`results.csv`)

| Epoch | Precision | Recall | mAP50 | mAP50-95 | 비고 |
| ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | 0.524 | 0.554 | 0.515 | 0.230 | 초기 워밍업 |
| 16 | 0.833 | 0.660 | 0.751 | 0.483 | 빠른 수렴 구간 |
| 31 | 0.883 | 0.680 | 0.791 | 0.561 | 중반 안정화 |
| 50 | 0.878 | 0.716 | 0.811 | 0.602 | 모자이크 종료 직전 |
| **57** | **0.862** | **0.735** | **0.811** | **0.619** | **Best Checkpoint (`best.pt`)** |
| 60 | 0.885 | 0.719 | 0.810 | 0.615 | 최종 에폭 |

### 5.2 최종 `best.pt` 클래스별 검증 성능 (`val` 395장, 754 인스턴스)

| 클래스 | 이미지 수 | 인스턴스 수 | Precision | Recall | mAP50 | mAP50-95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **all** | 395 | 754 | **0.862** | **0.735** | **0.811** | **0.619** |
| **person** | 301 | 474 | 0.872 | 0.691 | 0.775 | 0.586 |
| **bed** | 265 | 280 | 0.852 | 0.779 | 0.847 | 0.652 |

- RTX 3070 기준 추론 속도: 전처리 0.2 ms / 추론 2.1 ms / 후처리 0.7 ms

---

## 6. ESP32-S3용 INT8 양자화 (`esp-ppq`)

`training/scripts/export_espdl.py`를 통해 `best.pt`를 ESP-DL `dl::detect::yolo11PostProcessor` 호환 구조로 변환했다.

### 6.1 그래프 변환 및 양자화 방식
- **헤드 분리**: `Detect.forward`를 오버라이드해 박스 디코딩을 그래프에서 제거하고, 3개 스트라이드(8, 16, 32)의 원시 Conv 출력 6개(`box0`, `score0`, `box1`, `score1`, `box2`, `score2`)를 직접 출력 (`opset=13`, `onnxsim` 단순화 적용).
- **캘리브레이션**: `wakeupsir_v1/images/val`에서 균등 샘플링한 **실제 이미지 64장**을 ESP-DL `ImagePreprocessor`와 동일한 전처리(RGB, letterbox pad=114, `[0, 1]` 정규화)로 통과시켜 `esp32s3` 타깃 8-bit PTQ 수행.
- **FlatBuffers 검증**: 생성된 두 `.espdl` 파일 모두 입력 `['images']`, 출력 `['box0', 'score0', 'box1', 'score1', 'box2', 'score2']` 존재 확인 완료.

### 6.2 생성된 모델 파일

| 모델 파일 | 입력 해상도 | 출력 헤드 크기 (`box` / `score`) | 파일 크기 | SHA-256 |
| :--- | :---: | :--- | ---: | :--- |
| `models/wakeupsir_yolo11n_640_s8_v1.espdl` | 640×640 | 80×80, 40×40, 20×20 (`64` / `2`) | 2,816,928 B (2.69 MiB) | `5e1440c58b03038fe0c580d30c2e3ecbde2db7235bb0c5e8a87667812a341521` |
| `models/wakeupsir_yolo11n_416_s8_v1.espdl` | 416×416 | 52×52, 26×26, 13×13 (`64` / `2`) | 2,818,416 B (2.69 MiB) | `0589a8a4cf0835aa0d75541c6618375e7e96dd31c09828fa219b1fd68a6a3cd4` |

---

## 7. 기존 공식 모델 대비 비교

| 항목 | 기존 공식 640 (80클래스) | WakeupSir `v1-640` (2클래스) | WakeupSir `v1-416` (2클래스) |
| :--- | :---: | :---: | :---: |
| **모델 크기** | 2.86 MB | 2.82 MB | 2.82 MB |
| **분류 대상** | COCO 80클래스 | `person`, `bed` 2클래스 전용 | `person`, `bed` 2클래스 전용 |
| **예상 1회 추론 지연** | ~3.93초 (실측) | ~3.7~3.9초 (추정) | ~1.4~1.8초 (추정, 연산량 ~2.37배↓) |
| **후처리 / 출력 텐서** | 80채널 스캔 | 2채널 스캔 (1/40) | 2채널 스캔 + 공간 크기 축소 |
| **이불/누운 사람 대응** | 일반 COCO 한계 | `lying-in-bed` 특화 학습 | `lying-in-bed` 특화 학습 |
| **양자화 캘리브레이션** | 일반 COCO | 침대/침실 검증 이미지 64장 | 침대/침실 검증 이미지 64장 |

> **참고**: `v1-640`과 `v1-416`의 실제 ESP32-S3 추론 시간, PSRAM 잔여량, 실방 검출 정확도는 맥북 연결 실기에서 측정해 업데이트해야 한다.

---

## 8. 펌웨어 연동 및 맥북 실기 테스트 방법

기존 80클래스 환경은 그대로 유지하면서 `platformio.ini`, `CMakeLists.txt`, `src/CMakeLists.txt`, `src/main.cpp`, `src/yolo26/preview.cpp`에 2클래스(`WAKEUPSIR_TWO_CLASS`) 및 416 입력(`WAKEUPSIR_YOLO11N_416`, VGA 640×480 캡처) 환경을 추가했다.

```sh
# 1. 맥북에서 최신 모델 및 펌웨어 받기
git pull

# 2. 640x640 2클래스 모델 빌드 & 업로드
pio run -e wakeupsir-v1-640 -t upload --upload-port /dev/cu.usbmodem5D2F0134341

# 3. 416x416 2클래스 모델 빌드 & 업로드 (속도·정확도 비교용)
pio run -e wakeupsir-v1-416 -t upload --upload-port /dev/cu.usbmodem5D2F0134341

# 4. 시리얼 모니터 확인
pio device monitor --port /dev/cu.usbmodem5D2F0134341 --baud 115200
```

---

## 9. 현재 한계점 및 v2 개선 계획

1. **Roboflow 오토 라벨링 미검출 구간**: `lying-in-bed` 이미지 중 근접 샷이나 이불로 완전히 가려진 511장(`train`)은 `yolo11l.pt`가 `bed`를 검출하지 못해 `person`만 라벨링되어 있다.
2. **실제 카메라 도메인 갭**: v1은 COCO와 Roboflow 이미지로만 학습되어 OV3660 160° 광각 렌즈의 왜곡, 색감, 실제 방의 야간/아침 조명이 아직 반영되지 않았다.
3. **v2 계획**: 맥북 실기 테스트 중 웹 UI의 **사진 저장(`/image`)** 버튼으로 내 방 사진 50~150장(빈 침대, 누워 있음, 이불 덮음, 침대 밖 기상, 어두운/밝은 조명)을 수집·라벨링해 `wakeupsir_v1`에 추가한 뒤 v2 파인튜닝을 진행할 예정이다.
