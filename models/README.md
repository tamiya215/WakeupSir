# YOLO26n for ESP32-S3

`yolo26n_512_s8_s3.espdl` and the adapter sources in `src/yolo26` come from [Espressif ESP-DL, revision d2dcf39](https://github.com/espressif/esp-dl/tree/d2dcf39c32233a2cbadcb0c1980af7d85e4d979c/models/yolo26). The model uses 512 × 512 INT8 input and COCO labels. At startup the test firmware copies parameters to PSRAM when at least 7 MiB is available in one block. Otherwise ESP-DL reads them directly from flash.

`src/yolo26/kernels` contains additional ESP32-S3 kernels from the same ESP-DL revision. The MatMul and Resize C fallbacks use the rounding API provided by the Arduino SDK. The `conv3313` directory and the extra convolution selection rows use [ESP-DL v3.3.13](https://github.com/espressif/esp-dl/tree/v3.3.13/esp-dl), which matches the bundled Arduino library's selector ABI.

Model SHA-256

```text
b8c0dd3057b29676955ec3c0fd02786f54a365606fe9edda9e2e0bebbf0e228c
```

## YOLO11n 320 for ESP32-S3

The `wakeupsir-yolo11n` environment embeds Espressif's
[`coco_detect_yolo11n_320_s8_v1.espdl`](https://github.com/espressif/esp-dl/blob/v3.3.13/models/coco_detect/models/s3/coco_detect_yolo11n_320_s8_v1.espdl)
from ESP-DL v3.3.13. It uses 320 × 320 INT8 input, COCO labels, and the Arduino SDK's ESP-DL YOLO11 postprocessor. The local preview access point is `WakeupSir-YOLO11n`.

Model SHA-256

```text
69a2125826430a46dca7edeb9193324da12758be7bcfa34d862ce31f34152986
```

### Optimized YOLO11n build

`wakeupsir-yolo11n-optimized` builds the same model with ESP-IDF 6.1.1
and ESP-DL 3.3.17. The build uses the ESP32-S3's 64 KiB data cache,
80 MHz octal PSRAM, and performance compiler settings. It uses the
ESP-DL component's own operators and convolution kernels.

```sh
pio run -e wakeupsir-yolo11n-optimized
pio run -e wakeupsir-yolo11n-optimized -t upload --upload-port /dev/cu.usbmodem5D2F0134341
```

ESP-DL's build scripts require PyYAML in the ESP-IDF Python environment.
If the first build reports `No module named 'yaml'`, install it in the
environment PlatformIO created and rerun the build. For a standard macOS
installation of PlatformIO Core:

```sh
~/.platformio/penv/.espidf-6.1.1/bin/python -m pip install PyYAML==6.0.3
```

The optimized firmware provides the same camera and detection page on
`WakeupSir-YOLO11n-Opt`. The startup log reports the AP password. If the
log is unavailable on USB, set a local password under **WakeupSir** in
`pio run -e wakeupsir-yolo11n-optimized -t menuconfig` and rebuild. The
generated SDK configuration is ignored by Git.

On the WakeupSir ESP32-S3, a Wi-Fi request detected one person with
77.7% confidence. The model ran in 798 ms and the HTTP round trip took
1.30 s. The Arduino build measured about 5.3 s for the same model.

### YOLO11n 640 comparison build

`wakeupsir-yolo11n-optimized-640` uses VGA camera frames (640 × 480)
and the [Espressif ESP32-S3 640 × 640 INT8 model](https://github.com/espressif/esp-dl/blob/0826967a6df6e591f9b2d47117be15d0e3f1d2af/models/coco_detect/models/s3/coco_detect_yolo11n_s8_v1.espdl).
The model reads weights from flash so the available PSRAM can hold model
activations and camera frames. The detection button runs five frames in
sequence. When an inference takes longer than the one-second capture interval,
the next frame is captured after inference finishes. The `/detect` endpoint
can still measure a single frame.

Model SHA-256

```text
44f2354b72bd8267c34729e91adf456d5050e82fa3aa5b451ab956c67b732606
```

## WakeupSir v1 (2-class: `person`, `bed`)

Fine-tuned from official `yolo11n.pt` on a merged 2-class (`0: person`, `1: bed`) dataset combining COCO 2017 (`bed`-containing + extra `person` images: 4,082 train / 199 val) and Roboflow `lying-in-bed` v4 (1,377 train / 196 val, with 989 `bed` boxes auto-labeled via `yolo11l.pt`). Total: 5,459 train / 395 val images, trained 60 epochs at 640×640 on RTX 3070 (`mAP50 = 0.811`, `mAP50-95 = 0.619`; `person mAP50 = 0.775`, `bed mAP50 = 0.847`).

Quantized to ESP32-S3 INT8 `.espdl` via `esp-ppq 1.3.16` (64 real val calibration images):

- `wakeupsir-v1-640` (`wakeupsir_yolo11n_640_s8_v1.espdl`, 640 × 640 INT8)
  - SHA-256: `5e1440c58b03038fe0c580d30c2e3ecbde2db7235bb0c5e8a87667812a341521`
- `wakeupsir-v1-416` (`wakeupsir_yolo11n_416_s8_v1.espdl`, 416 × 416 INT8)
  - SHA-256: `0589a8a4cf0835aa0d75541c6618375e7e96dd31c09828fa219b1fd68a6a3cd4`

## WakeupSir v1.1 evaluation

The v1 device test reported lower person detection than the official COCO model. The same-image FP32 benchmark reproduced the drop on COCO images containing people and no beds. The 640 model's box recall fell from 69.0% to 53.5% at confidence 0.25 and match IoU 0.50. The 416 v1 score head also used a coarser scale on its largest-stride output, with exponent `0`.

The v1.1 pipeline compares both input sizes against official `yolo11n.pt` on held-out COCO and Roboflow annotations. The export gate checks the simulated detections, graphwise quantization error, and the six INT8 output tensor descriptors. The dataset, comparison method, and model results are recorded in [the model report](WAKEUPSIR_V1_MODEL_REPORT.md#10-v1-실기-후속-분석과-v11-재학습).

## WakeupSir v2 416

The dataset, training runs, quantization commands, and comparison with v1 and official YOLO11n are documented in the [v2 training report](WAKEUPSIR_V2_TRAINING_REPORT.md).

`wakeupsir_yolo11n_416_s8_v2.espdl` passed FP32 and INT8 host validation. The 2,818,496-byte model uses 416 × 416 INT8 RGB input and two classes, `person` and `bed`. Its three score exponents are `(-3, -3, -2)`. SHA-256 is `5474b232d14a930c89ee8b73be40b11137b6127c7d93cab4c34f052950164a81`.

Build and flash the 416 model on the Mac with `pio run -e wakeupsir-v2-416 -t upload`. The ESP32-S3 has booted with the v2 model and captured VGA JPEGs from the OV3660. The 640 candidate passed FP32 evaluation and was withheld after its INT8 detection gate failed. See [the model report](WAKEUPSIR_V1_MODEL_REPORT.md#10-v1-실기-후속-분석과-v11-재학습) for the metric tables and calibration details.

### ESPDet-Pico 224 face detection

The v2-416 build embeds the ESP32-S3 INT8 face model from Espressif's
[`human_face_detect` 0.5.3 package](https://components.espressif.com/components/espressif/human_face_detect/versions/0.5.3).
It runs on frames where YOLO11n finds no person. The preview labels the face
box separately. Matching face detections in two frames can confirm person
presence. The model's [MIT license](espdet-pico/LICENSE) is included alongside it.

Model SHA-256

```text
c9a991e00aeca4009eb2771e3fccf7a7ff8a47781a90dc66701692fcdf1f1b5e
```
