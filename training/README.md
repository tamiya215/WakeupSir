# WakeupSir 모델 학습 및 ESP-DL 양자화

데스크탑 GPU(CUDA)에서 `0: person`, `1: bed` 2클래스 YOLO11n 모델을 파인튜닝하고, ESP32-S3용 INT8 `.espdl` 모델로 변환하기 위한 디렉터리입니다.

## 폴더 구조

- `datasets/` *(Git 제외)*: COCO 선별 데이터, Roboflow zip 및 병합된 학습 데이터셋
- `runs/` *(Git 제외)*: Ultralytics 학습 체크포인트 및 로그
- `.venv/` *(Git 제외)*: `uv`로 관리되는 Python 3.11 CUDA 가상환경
- `scripts/`: 데이터셋 다운로드/병합, 학습, `esp-ppq` `.espdl` 변환 스크립트

## 환경 세팅

```powershell
cd training
uv sync
```
