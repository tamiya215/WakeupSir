#include "preview.hpp"
#include "yolo26.hpp"
#include <algorithm>
#include <dl_module_concat.hpp>
#include <dl_module_creator.hpp>
#include <dl_module_matmul.hpp>
#include <dl_module_max_pool.hpp>
#include <dl_module_requantize_linear.hpp>
#include <dl_module_reshape.hpp>
#include <dl_module_resize.hpp>
#include <dl_module_softmax.hpp>
#include <dl_module_swish.hpp>
#include <dl_module_transpose.hpp>
#ifdef WAKEUPSIR_YOLO11N
#include <dl_base_shape.hpp>
#include <dl_detect_yolo11_postprocessor.hpp>
#include <dl_image_jpeg.hpp>
#include <dl_module_slice.hpp>
#include <dl_module_split.hpp>
#endif
#include <esp_heap_caps.h>
#include <esp_timer.h>
#include <memory>

extern const char wakeupsir_detector_model[];
extern bool yoloMissingKernel;

namespace {
constexpr int kMaxDetections = 12;
constexpr int kClassCount = 80;
constexpr float kThreshold = 0.25f;
std::unique_ptr<dl::Model> model;
#ifdef WAKEUPSIR_YOLO11N
constexpr int kInputSide = 320;
constexpr char kModelName[] = "YOLO11n";
std::unique_ptr<dl::image::ImagePreprocessor> preprocessor;
std::unique_ptr<dl::detect::yolo11PostProcessor> detector;
#else
constexpr int kInputSide = 512;
constexpr char kModelName[] = "YOLO26";
std::unique_ptr<YOLO26> detector;
#endif

void registerYoloOperators() {
  // Arduino links a reduced ESP-DL registry. Use the SDK's existing implementations.
  using namespace dl::module;
  auto *registry = ModuleCreator::get_instance();
  registry->register_dl_modules();
  registry->register_module("Concat", Concat::deserialize);
  registry->register_module("MatMul", MatMul::deserialize);
  registry->register_module("MaxPool", MaxPool::deserialize);
  registry->register_module("QuantizeLinear", RequantizeLinear::deserialize);
  registry->register_module("Reshape", Reshape::deserialize);
  registry->register_module("Resize", Resize::deserialize);
  registry->register_module("Softmax", Softmax::deserialize);
  registry->register_module("Swish", Swish::deserialize);
  registry->register_module("Transpose", Transpose::deserialize);
#ifdef WAKEUPSIR_YOLO11N
  registry->register_module("Slice", Slice::deserialize);
  registry->register_module("Split", Split::deserialize);
#endif
}

bool detect(const camera_fb_t &frame, std::vector<dl::detect::result_t> &boxes, unsigned &elapsedMs) {
  if (!detector || frame.format != PIXFORMAT_JPEG || !frame.buf || !frame.len) {
    return false;
  }
#ifdef WAKEUPSIR_YOLO11N
  const dl::image::jpeg_img_t jpeg{.data = frame.buf, .data_len = frame.len};
  const auto image = dl::image::sw_decode_jpeg(jpeg, dl::image::DL_IMAGE_PIX_TYPE_RGB888);
#else
  const auto image = detector->decode_jpeg(frame.buf, frame.len);
#endif
  if (!image.data) {
    return false;
  }
#ifdef WAKEUPSIR_YOLO11N
  preprocessor->preprocess(image);
#else
  detector->preprocess(image);
#endif
  heap_caps_free(image.data);

  const int64_t start = esp_timer_get_time();
  yoloMissingKernel = false;
  model->run();
  elapsedMs = (esp_timer_get_time() - start) / 1000;
  if (yoloMissingKernel) {
    printf("[%s] Inference failed: required kernel not registered\n", kModelName);
    fflush(stdout);
    return false;
  }
#ifdef WAKEUPSIR_YOLO11N
  detector->clear_result();
  detector->postprocess();
  const auto &results = detector->get_result(frame.width, frame.height);
  boxes.assign(results.begin(), results.end());
#else
  boxes = detector->postprocess(model->get_outputs());
  std::sort(boxes.begin(), boxes.end(), dl::detect::greater_box);

  const float scale = static_cast<float>(kInputSide) / std::max(frame.width, frame.height);
  const int padX = (kInputSide - static_cast<int>(frame.width * scale)) / 2;
  const int padY = (kInputSide - static_cast<int>(frame.height * scale)) / 2;
  for (auto &box : boxes) {
    box.box[0] = (box.box[0] - padX) / scale;
    box.box[1] = (box.box[1] - padY) / scale;
    box.box[2] = (box.box[2] - padX) / scale;
    box.box[3] = (box.box[3] - padY) / scale;
    box.limit_box(frame.width, frame.height);
  }
#endif
  printf("[%s] Inference OK: %u ms, %zu detections\n", kModelName, elapsedMs, boxes.size());
  for (const auto &box : boxes) {
    if (box.category >= 0 && box.category < kClassCount) {
      printf("[%s] %s %.2f [%d,%d,%d,%d]\n", kModelName, coco_classes[box.category], box.score,
             box.box[0], box.box[1], box.box[2], box.box[3]);
    }
  }
  fflush(stdout);
  return true;
}

bool supportedTensors(dl::Model &candidate) {
  const auto &inputs = candidate.get_inputs();
  if (inputs.size() != 1 || !inputs.begin()->second || !inputs.begin()->second->data ||
      inputs.begin()->second->shape != std::vector<int>{1, kInputSide, kInputSide, 3} ||
      inputs.begin()->second->dtype != dl::DATA_TYPE_INT8) {
    return false;
  }
  const auto &outputs = candidate.get_outputs();
#ifdef WAKEUPSIR_YOLO11N
  for (int stage = 0; stage < 3; ++stage) {
    const int side = kInputSide / (8 << stage);
    for (const auto &[prefix, channels] : {std::pair{"box", 64}, std::pair{"score", kClassCount}}) {
      const auto output = outputs.find(prefix + std::to_string(stage));
      if (output == outputs.end() || !output->second || !output->second->data ||
          output->second->dtype != dl::DATA_TYPE_INT8 ||
          output->second->shape != std::vector<int>{1, side, side, channels}) {
        return false;
      }
    }
  }
#else
  for (const char *name : {"one2one_p3_box", "one2one_p4_box", "one2one_p5_box",
                           "one2one_p3_cls", "one2one_p4_cls", "one2one_p5_cls"}) {
    const auto output = outputs.find(name);
    if (output == outputs.end() || !output->second || !output->second->data) {
      return false;
    }
  }
#endif
  return true;
}

esp_err_t sendJpeg(httpd_req_t *request, camera_fb_t *frame) {
  if (!frame) return httpd_resp_send_err(request, HTTPD_500_INTERNAL_SERVER_ERROR, "Camera frame unavailable");
  httpd_resp_set_type(request, "image/jpeg");
  httpd_resp_set_hdr(request, "Cache-Control", "no-store");
  const esp_err_t result = httpd_resp_send(request, reinterpret_cast<const char *>(frame->buf), frame->len);
  esp_camera_fb_return(frame);
  return result;
}
}  // namespace

bool startObjectDetector(camera_fb_t *sample) {
  if (!sample) {
    printf("[%s] No startup JPEG\n", kModelName);
    return false;
  }
  const size_t freePsram = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
  const bool copyParameters = heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM) >= 7 * 1024 * 1024;
  printf("[%s] Loading INT8 %d model; weights in %s; free PSRAM %zu bytes\n", kModelName,
         kInputSide, copyParameters ? "PSRAM" : "flash", freePsram);
  fflush(stdout);
  registerYoloOperators();
  auto candidate = std::make_unique<dl::Model>(wakeupsir_detector_model, fbs::MODEL_LOCATION_IN_FLASH_RODATA,
                                               0, dl::MEMORY_MANAGER_GREEDY, nullptr, copyParameters);
  if (!supportedTensors(*candidate)) {
    printf("[%s] Model tensors unavailable or incompatible\n", kModelName);
    return false;
  }
  printf("[%s] Model ready; free PSRAM %zu bytes, largest block %zu bytes\n", kModelName,
         heap_caps_get_free_size(MALLOC_CAP_SPIRAM), heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM));
  fflush(stdout);
  model = std::move(candidate);
#ifdef WAKEUPSIR_YOLO11N
  preprocessor = std::make_unique<dl::image::ImagePreprocessor>(model.get(),
      std::array<float, 3>{0, 0, 0}, std::array<float, 3>{255, 255, 255});
  preprocessor->enable_letterbox({114, 114, 114});
  const std::vector<dl::detect::anchor_point_stage_t> stages{{8, 8, 4, 4}, {16, 16, 8, 8}, {32, 32, 16, 16}};
  detector = std::make_unique<dl::detect::yolo11PostProcessor>(
      model.get(), preprocessor.get(), kThreshold, 0.7f, kMaxDetections, stages);
#else
  detector = std::make_unique<YOLO26>(model.get(), kMaxDetections, kThreshold);
#endif
  std::vector<dl::detect::result_t> boxes;
  unsigned elapsedMs = 0;
  return detect(*sample, boxes, elapsedMs);
}

esp_err_t handleDetectionPreview(httpd_req_t *request) {
  return sendJpeg(request, esp_camera_fb_get());
}

esp_err_t handleObjectDetection(httpd_req_t *request) {
  // Drop the queued JPEG so the camera can supply a fresh detection frame.
  if (esp_camera_available_frames()) {
    camera_fb_t *queued = esp_camera_fb_get();
    if (queued) esp_camera_fb_return(queued);
  }
  camera_fb_t *frame = esp_camera_fb_get();
  std::vector<dl::detect::result_t> boxes;
  unsigned elapsedMs = 0;
  if (!frame || !detect(*frame, boxes, elapsedMs)) {
    if (frame) esp_camera_fb_return(frame);
    return httpd_resp_send_err(request, HTTPD_500_INTERNAL_SERVER_ERROR, "Camera inference failed");
  }

  char json[1400] = "[";
  size_t used = 1;
  for (const auto &box : boxes) {
    if (box.category < 0 || box.category >= kClassCount || box.box_area() <= 0) continue;
    const int written = snprintf(json + used, sizeof(json) - used,
                                 "%s{\"label\":\"%s\",\"score\":%.3f,\"box\":[%d,%d,%d,%d]}",
                                 used == 1 ? "" : ",", coco_classes[box.category], box.score,
                                 box.box[0], box.box[1], box.box[2], box.box[3]);
    if (written < 0 || static_cast<size_t>(written) >= sizeof(json) - used - 1) break;
    used += written;
  }
  json[used++] = ']';
  json[used] = '\0';
  char duration[16];
  snprintf(duration, sizeof(duration), "%u", elapsedMs);
  httpd_resp_set_hdr(request, "X-Detections", json);
  httpd_resp_set_hdr(request, "X-Inference-Ms", duration);
  return sendJpeg(request, frame);
}
