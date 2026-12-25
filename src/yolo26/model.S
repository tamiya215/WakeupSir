    .section .rodata.wakeupsir_detector, "a", @progbits
    .balign 16
    .global wakeupsir_detector_model
wakeupsir_detector_model:
#ifdef WAKEUPSIR_MODEL_PATH
    .incbin WAKEUPSIR_MODEL_PATH
#elif defined(WAKEUPSIR_YOLO11N)
    .incbin "models/coco_detect_yolo11n_320_s8_v1.espdl"
#else
    .incbin "models/yolo26n_512_s8_s3.espdl"
#endif
    .size wakeupsir_detector_model, . - wakeupsir_detector_model

#ifdef WAKEUPSIR_FACE_MODEL_PATH
    .balign 16
    .global wakeupsir_face_model
wakeupsir_face_model:
    .incbin WAKEUPSIR_FACE_MODEL_PATH
    .size wakeupsir_face_model, . - wakeupsir_face_model
#endif
