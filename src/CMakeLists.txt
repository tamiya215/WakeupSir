idf_component_register(
    SRCS "main.cpp" "yolo26/coco_classes.cpp" "yolo26/model.S" "yolo26/preview.cpp"
    PRIV_REQUIRES esp_event esp_http_server esp_netif esp_psram esp_timer esp_wifi nvs_flash spi_flash
)

if(WAKEUPSIR_TWO_CLASS)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE WAKEUPSIR_TWO_CLASS)
    if(WAKEUPSIR_YOLO11N_416)
        if(WAKEUPSIR_V2)
            set(model "${PROJECT_DIR}/models/wakeupsir_yolo11n_416_s8_v2.espdl")
            set(face_model "${PROJECT_DIR}/models/espdet-pico/espdet_pico_224_224_face.espdl")
            target_compile_definitions(${COMPONENT_LIB} PRIVATE
                WAKEUPSIR_V2 WAKEUPSIR_FACE_MODEL_PATH="${face_model}"
            )
        else()
            set(model "${PROJECT_DIR}/models/wakeupsir_yolo11n_416_s8_v1.espdl")
        endif()
        target_compile_definitions(${COMPONENT_LIB} PRIVATE WAKEUPSIR_YOLO11N_416)
    else()
        set(model "${PROJECT_DIR}/models/wakeupsir_yolo11n_640_s8_v1.espdl")
        target_compile_definitions(${COMPONENT_LIB} PRIVATE WAKEUPSIR_YOLO11N_640)
    endif()
elseif(WAKEUPSIR_YOLO11N_640)
    set(model "${PROJECT_DIR}/models/coco_detect_yolo11n_s8_v1.espdl")
    target_compile_definitions(${COMPONENT_LIB} PRIVATE WAKEUPSIR_YOLO11N_640)
else()
    set(model "${PROJECT_DIR}/models/coco_detect_yolo11n_320_s8_v1.espdl")
endif()
set_source_files_properties(yolo26/model.S PROPERTIES OBJECT_DEPENDS "${model};${face_model}")
target_compile_definitions(${COMPONENT_LIB} PRIVATE
    WAKEUPSIR_OPTIMIZED_ESP_DL
    WAKEUPSIR_OBJECT_DETECTION
    WAKEUPSIR_YOLO11N
    WAKEUPSIR_MODEL_PATH="${model}"
)
