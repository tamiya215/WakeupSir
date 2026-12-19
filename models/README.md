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
