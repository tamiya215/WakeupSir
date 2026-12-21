# WakeupSir v2 416 학습 및 검증 보고서

배포 모델은 [`wakeupsir_yolo11n_416_s8_v2.espdl`](wakeupsir_yolo11n_416_s8_v2.espdl)이다. ESP32-S3에서 `person`과 `bed`를 검출하며, 416 입력에서 FP32와 INT8 호스트 검증을 통과했다. 640 입력 후보는 INT8에서 누운 사람 검출이 크게 줄어 배포를 보류했다.

## 1. 데이터 구성

v1 맥북 실기에서 일반 사람을 자주 놓쳤다. v1 학습에 사용한 COCO 일반 사람 단독 이미지는 400장이었다. v1.1에서 3,600장으로 늘리고, v2에서 기존 이미지를 모두 유지하면서 4,400장을 추가해 8,000장으로 확장했다.

| 단계 | COCO 일반 사람 단독 | COCO 침대 포함 | Roboflow 학습 | 총 학습 |
| --- | ---: | ---: | ---: | ---: |
| v1 | 400 | 3,682 | 1,377 | 5,459 |
| v1.1 | 3,600 | 3,682 | 1,240 | 8,522 |
| v2 | 8,000 | 3,682 | 1,240 | 12,922 |

COCO 주석 아카이브와 이미 받아 둔 이미지를 재사용했다. COCO의 `person`과 `bed`를 각각 클래스 0과 1로 매핑했다. Roboflow의 기존 테스트 65장 중 59장이 학습 이미지와 같은 원본 사진에서 파생되어, 원본 사진 단위로 전체를 다시 분할했다. 세 분할 사이에 같은 원본이 없음을 확인했다. Roboflow의 누운 사람 라벨은 클래스 0으로 매핑했고, 침대 자동 라벨은 학습·검증에만 사용했다.

v1.1과 v2는 바이트 단위로 동일한 검증 383장과 테스트 399장을 사용했다. 테스트에서 일반 사람은 침대 라벨 없는 COCO 150장(정답 박스 568개), 누운 사람은 Roboflow 175장(175개), 침대는 COCO 224장(79개, 침대가 없는 이미지 포함)으로 평가했다. 일반 사람 평가군은 COCO의 이미지 구성으로 구분했으며 자세 라벨을 사용하지 않았다.

## 2. 재학습과 체크포인트 선택

Windows RTX 3070에서 Python 3.11.15, PyTorch 2.14.1+cu126, Ultralytics 8.4.250을 사용했다. 두 단계 모두 640 입력, 배치 24, AdamW, cosine 학습률 스케줄, warmup 1에폭, mosaic 0.5를 적용했다. 마지막 6에폭에는 mosaic를 끄고 학습했다.

| 단계 | 초기 가중치 | 고정 모듈 | 초기 학습률 | 에폭 | 검증 mAP50 / mAP50–95 |
| --- | --- | --- | ---: | ---: | ---: |
| v1.1 | 공식 YOLO11n | 0–9 | 0.0015 | 30 | 0.829 / 0.606 |
| v2 | v1.1 `best.pt` | 0–10 | 0.001 | 25 | 0.833 / 0.615 |

v1.1은 공식 가중치를 두 클래스에 매핑해 학습했다. 별도 테스트의 일반 사람 검출이 공식 모델보다 낮아 양자화를 진행하지 않았다. v2는 COCO 보강과 함께 고정된 공식 YOLO11n의 검출 헤드 입력 특징을 교사로 사용했다. 특징 증류 가중치는 1.0이다. 최종 v2 `best.pt`가 416의 FP32 게이트를 통과해 배포 모델의 기반이 됐다.

640에서는 공식 YOLO11n의 특징 추출부와 박스 회귀부를 고정한 분류 헤드 보정 후보가 FP32 게이트를 통과했다. INT8에서 누운 사람 정답 검출은 147/175건에서 111/175건으로 줄었고, 정답 검출 confidence 중앙값은 79.7%에서 50.0%로 떨어졌다. 이 후보는 v2 416의 기반 가중치와 다르다.

## 3. 416 양자화

Ultralytics 모델을 ONNX로 내보내면서 각 stride의 박스 회귀와 분류 logit을 분리했다. ESP-PPQ 1.3.16에서 학습 이미지 48장으로 percentile 캘리브레이션을 수행했다. C2PSA와 분류 헤드에서 연산 블록당 80스텝의 양자화 임계값 학습(TQT)을 적용했다. 학습 이미지에서 FP32와 양자화 logit을 대조해 confidence 0.25 부근의 바이어스를 보정했고, 사람 클래스에는 추정 보정량의 75%를 적용했다.

| 점검 항목 | v1 참고치 | v2 416 |
| --- | ---: | ---: |
| C2PSA FFN Graphwise 오차 | 63.96% | 15.98% |
| 어텐션 MatMul Graphwise 오차 | 33.78% | 10.23% |
| 분류 헤드 최대 Graphwise 오차 | 약 28–30% | 9.57% / 11.72% |
| `score0/1/2` exponent | −2 / −1 / 0 (v1 416) | −3 / −3 / −2 |

오차 참고치는 이전 v1 분석에서 보고된 값으로, 같은 샘플로 다시 측정한 수치와 구분한다. 최종 구성은 내부 연산까지 INT8이다. 입력은 `[1, 416, 416, 3]`, 출력은 stride 8·16·32에 대응하는 52²·26²·13² INT8 NHWC 텐서 6개다. 박스는 64채널, 점수는 2채널이다.

## 4. 공식 모델 및 v1과 비교

동일한 테스트 이미지에서 정답 박스 IoU 0.50, confidence 0.25, NMS IoU 0.70 및 이미지당 최대 12건을 적용해 재현율을 계산했다. AP50은 confidence 0.01 이상에서 최대 300개 후보로 계산했다. INT8 모델은 ESP-PPQ `TorchExecutor`로 실행했다.

| 416 평가 항목 | 공식 FP32 재현율 / AP50 | v1 FP32 재현율 / AP50 | v2 FP32 재현율 / AP50 | v2 INT8 재현율 / AP50 |
| --- | ---: | ---: | ---: | ---: |
| COCO 일반 사람 | 61.4% / 71.4% | 48.9% / 55.0% | 63.7% / 72.5% | **61.4% / 70.3%** |
| Roboflow 누운 사람 | 69.1% / 75.8% | 97.7% / 98.0% | 96.0% / 96.9% | **94.3% / 94.1%** |
| COCO 침대 | 54.4% / 60.3% | 68.4% / 66.1% | 65.8% / 72.6% | **64.6% / 70.6%** |

- **v1 대비** 일반 사람 정답 검출이 278건에서 349건으로 늘었다(+12.5%p). 누운 사람은 171건에서 165건(−3.4%p), 침대는 54건에서 51건(−3.8%p)으로 줄었다. 침대 AP50은 4.5%p 올랐다.
- **공식 모델 대비** 일반 사람 정답 검출은 349건으로 같았고 AP50은 1.1%p 낮았다. 누운 사람은 44건(+25.1%p), 침대는 8건(+10.1%p) 더 검출했다.
- **v2 INT8 정답 검출 confidence 중앙값**은 일반 사람 70.6%, 누운 사람 81.8%, 침대 73.1%였다. 전체 검출 중 정답은 각각 349/444건, 165/165건, 51/70건이었다.

## 5. 기대 효과와 실기 확인 항목

방 안에서 서 있거나 앉아 있는 사람을 v1보다 덜 놓쳐, 침대 주변과 침대 밖에서 사람 위치를 더 안정적으로 관찰할 가능성이 있다. v1 대비 누운 사람과 침대의 고정 임계값 재현율이 하락했으므로, 이불에 가려진 사람과 빈 침대를 놓치는 빈도도 함께 확인해야 한다. 기상 판정 성공률은 이번 평가에서 측정하지 않았다.

416 입력의 공간 격자는 640 입력 대비 약 42%다. 이 비율은 실제 ESP32-S3 지연 시간이나 PSRAM 사용량의 측정치와 다르다. 호스트 수치는 v1·공식 FP32와 v2 INT8의 비교다. 세 ESP-DL 바이너리를 동일한 OV3660 프레임과 조명에서 테스트해 사람·침대의 정답 검출, 오탐, confidence, 프레임당 지연, 잔여 PSRAM을 기록해야 기기에서의 차이를 확인할 수 있다.

## 6. 배포 및 재현

- PlatformIO 환경은 `wakeupsir-v2-416`이다. 맥북에서 `pio run -e wakeupsir-v2-416 -t upload`로 플래시하고 시리얼의 `WakeupSir v2 416`을 확인한다.
- 모델 크기는 2,818,496바이트다. SHA-256은 `5474b232d14a930c89ee8b73be40b11137b6127c7d93cab4c34f052950164a81`이다.
- 학습 로그는 로컬 `training/runs/detect/yolo11n_person_bed_640_v1_1_grouped`, `training/runs/detect/yolo11n_person_bed_640_v2`에 있다. 평가는 `training/runs/v2_evaluation/fp32_test_416.json`과 `int8_416_v2_tqt_balanced_test.json`에서 확인할 수 있다. 원본 이미지, PyTorch 체크포인트, 중간 변환 산출물은 로컬에서 관리한다.

다음 명령은 저장소 루트에서 실행한다. `$roboflow`는 Roboflow YOLO 데이터 폴더 또는 ZIP으로, `$labels`는 v1에서 생성한 자동 라벨 캐시로 지정한다. 캐시가 없으면 `--label-cache $labels` 대신 `--autolabel-model training/datasets/yolo11l.pt`를 사용해 침대 라벨을 다시 생성할 수 있다. 캐시를 재생성하면 원래 학습과 완전히 동일한 결과가 보장되지는 않는다.

```powershell
$python = "training/.venv/Scripts/python.exe"
$roboflow = "../Lying in bed.v4i.yolov11"
$labels = "training/datasets/wakeupsir_v1"
$coco = "training/datasets/coco_bed_person_v1_1"
$cocoV2 = "training/datasets/coco_bed_person_v2"
$dataset = "training/datasets/wakeupsir_v2"
$v11 = "training/runs/detect/yolo11n_person_bed_640_v1_1_grouped/weights/best.pt"
$weights = "training/runs/detect/yolo11n_person_bed_640_v2/weights/best.pt"
$run = "training/runs/v2_evaluation"

& $python training/scripts/download_coco_bed_person.py --out $coco --extra-person-train 3600 --workers 24
& $python training/scripts/prepare_dataset.py --coco $coco --roboflow $roboflow --label-cache $labels
& $python training/scripts/train_yolo11n.py --batch 24 --workers 4

& $python training/scripts/download_coco_bed_person.py --out $cocoV2 --cache $coco `
  --keep-cached-person --extra-person-train 8000 --workers 24
& $python training/scripts/prepare_dataset.py --coco $cocoV2 --roboflow $roboflow `
  --label-cache $labels --out $dataset
& $python training/scripts/train_yolo11n.py --data "$dataset/data.yaml" --model $v11 `
  --teacher training/datasets/yolo11n.pt --name yolo11n_person_bed_640_v2 `
  --freeze 11 --lr0 0.001 --epochs 25 --batch 24 --workers 4

& $python training/scripts/evaluate_detector.py --dataset $dataset `
  --official training/datasets/yolo11n.pt --candidate $weights `
  --size 416 --out "$run/fp32_test_416.json"

& $python training/scripts/export_espdl.py --dataset $dataset --weights $weights `
  --fp32-report "$run/fp32_test_416.json" --imgsz 416 --calib-images 48 `
  --calibration percentile --score-exponent -3 -3 -2 `
  --threshold-training-prefix "/model.10/m/m.0/" `
  --threshold-training-prefix "/model.23/cv3." --score-bias-calibration `
  --person-bias-weight 0.75 --report "$run/int8_416_v2_tqt_balanced_test.json" `
  --out "$run/release_416_v2_tqt_balanced.espdl"
```

v1의 학습 내역과 v1.1 및 640 실험의 추가 결과는 [기존 모델 보고서](WAKEUPSIR_V1_MODEL_REPORT.md)에 있다.
