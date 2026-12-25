#include "preview.hpp"
#ifdef WAKEUPSIR_YOLO11N
#include "coco_classes.hpp"
#include <dl_detect_yolo11_postprocessor.hpp>
#include <dl_image_jpeg.hpp>
#ifdef WAKEUPSIR_V2
#include <dl_detect_espdet_postprocessor.hpp>
#endif
#ifdef WAKEUPSIR_TWO_CLASS
#include <dl_math.hpp>
#include <cmath>
#include <limits>
#endif
#else
#include "yolo26.hpp"
#endif
#include <algorithm>
#ifndef WAKEUPSIR_OPTIMIZED_ESP_DL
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
#include <dl_module_slice.hpp>
#include <dl_module_split.hpp>
#endif
#endif
#include <esp_heap_caps.h>
#include <esp_timer.h>
#ifdef WAKEUPSIR_OPTIMIZED_ESP_DL
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <cstring>
#endif
#include <memory>

extern const char wakeupsir_detector_model[];
#ifdef WAKEUPSIR_V2
extern const char wakeupsir_face_model[];
#endif
#ifndef WAKEUPSIR_OPTIMIZED_ESP_DL
extern bool yoloMissingKernel;
#endif

namespace {
constexpr int kMaxDetections = 12;
#ifdef WAKEUPSIR_TWO_CLASS
constexpr int kClassCount = 2;
constexpr int kPersonClass = 0;
constexpr int kBedClass = 1;
#ifdef WAKEUPSIR_V2
constexpr int kFaceClass = kClassCount;
std::unique_ptr<dl::Model> faceModel;
std::unique_ptr<dl::image::ImagePreprocessor> facePreprocessor;
std::unique_ptr<dl::detect::ESPDetPostProcessor> faceDetector;
#endif
constexpr const char *kTwoClasses[kClassCount] = {"person", "bed"};
inline const char *className(int category) {
#ifdef WAKEUPSIR_V2
  if (category == kFaceClass) return "face";
#endif
  return (category >= 0 && category < kClassCount) ? kTwoClasses[category] : "unknown";
}
#else
constexpr int kClassCount = 80;
#ifdef WAKEUPSIR_OPTIMIZED_ESP_DL
constexpr int kPersonClass = 0;
constexpr int kBedClass = 59;
#endif
inline const char *className(int category) {
  return (category >= 0 && category < kClassCount) ? coco_classes[category] : "unknown";
}
#endif
constexpr float kThreshold = 0.25f;
#ifdef WAKEUPSIR_OPTIMIZED_ESP_DL
bool isPersonEvidence(int category) {
#ifdef WAKEUPSIR_V2
  if (category == kFaceClass) return true;
#endif
  return category == kPersonClass;
}
#endif
#ifdef WAKEUPSIR_TWO_CLASS
#ifdef WAKEUPSIR_V2
constexpr float kPersonThreshold = 0.08f;
constexpr float kBedThreshold = kThreshold;
#else
constexpr float kPersonThreshold = 0.10f;
#ifdef WAKEUPSIR_YOLO11N_416
constexpr float kBedThreshold = 0.40f;
#else
constexpr float kBedThreshold = kThreshold;
#endif
#endif
constexpr const char *kScoreTensors[] = {"score0", "score1", "score2"};
#endif
std::unique_ptr<dl::Model> model;
#ifdef WAKEUPSIR_YOLO11N
#ifdef WAKEUPSIR_YOLO11N_640
constexpr int kInputSide = 640;
#ifdef WAKEUPSIR_TWO_CLASS
constexpr char kModelName[] = "WakeupSir v1 640";
#else
constexpr char kModelName[] = "YOLO11n 640";
#endif
#elif defined(WAKEUPSIR_YOLO11N_416)
constexpr int kInputSide = 416;
#ifdef WAKEUPSIR_V2
constexpr char kModelName[] = "WakeupSir v2 416";
#else
constexpr char kModelName[] = "WakeupSir v1 416";
#endif
#else
constexpr int kInputSide = 320;
constexpr char kModelName[] = "YOLO11n";
#endif
std::unique_ptr<dl::image::ImagePreprocessor> preprocessor;
std::unique_ptr<dl::detect::yolo11PostProcessor> detector;
#else
constexpr int kInputSide = 512;
constexpr char kModelName[] = "YOLO26";
std::unique_ptr<YOLO26> detector;
#endif

#ifndef WAKEUPSIR_OPTIMIZED_ESP_DL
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
#endif

#ifdef WAKEUPSIR_OPTIMIZED_ESP_DL
int boxIntersectionArea(const int *a, const int *b) {
  const int width = std::max(0, std::min(a[2], b[2]) - std::max(a[0], b[0]));
  const int height = std::max(0, std::min(a[3], b[3]) - std::max(a[1], b[1]));
  return width * height;
}
#endif

#ifdef WAKEUPSIR_V2
bool samePersonBoxes(const int *a, const int *b) {
  const int areaA = (a[2] - a[0]) * (a[3] - a[1]);
  const int areaB = (b[2] - b[0]) * (b[3] - b[1]);
  const int smaller = std::min(areaA, areaB);
  if (smaller <= 0) return false;
  const int intersection = boxIntersectionArea(a, b);
  const int total = areaA + areaB - intersection;
  return intersection >= smaller * 0.85f ||
         (intersection >= smaller * 0.50f && intersection >= total * 0.20f);
}

void suppressOverlappingPersonBoxes(std::vector<dl::detect::result_t> &boxes) {
  std::stable_sort(boxes.begin(), boxes.end(), [](const auto &a, const auto &b) {
    if (a.score != b.score) return a.score > b.score;
    return a.box_area() > b.box_area();
  });
  for (auto current = boxes.begin(); current != boxes.end(); ++current) {
    if (current->category != kPersonClass || current->box_area() <= 0) continue;
    const auto duplicate = [&](const auto &other) {
      if (other.category != kPersonClass || other.box_area() <= 0) return false;
      return samePersonBoxes(current->box.data(), other.box.data());
    };
    boxes.erase(std::remove_if(current + 1, boxes.end(), duplicate), boxes.end());
  }
}

void detectFaceFallback(const dl::image::img_t &image, std::vector<dl::detect::result_t> &boxes,
                        unsigned &elapsedMs) {
  if (!faceDetector || std::any_of(boxes.begin(), boxes.end(), [](const auto &box) {
        return box.category == kPersonClass && box.box_area() > 0;
      })) return;

  const int64_t start = esp_timer_get_time();
  facePreprocessor->preprocess(image);
  faceModel->run();
  faceDetector->clear_result();
  faceDetector->postprocess();
  const auto &faces = faceDetector->get_result(image.width, image.height);
  for (const auto &face : faces) {
    if (face.box_area() <= 0) continue;
    boxes.push_back(face);
    boxes.back().category = kFaceClass;
  }
  const unsigned faceMs = (esp_timer_get_time() - start) / 1000;
  elapsedMs += faceMs;
  printf("[%s] Face fallback: %u ms, %zu face detections\n", kModelName, faceMs, faces.size());
}
#endif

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
#ifdef WAKEUPSIR_V2
  const std::unique_ptr<void, decltype(&heap_caps_free)> decoded(image.data, heap_caps_free);
#else
  heap_caps_free(image.data);
#endif

  const int64_t start = esp_timer_get_time();
#ifndef WAKEUPSIR_OPTIMIZED_ESP_DL
  yoloMissingKernel = false;
#endif
  model->run();
  elapsedMs = (esp_timer_get_time() - start) / 1000;
#ifndef WAKEUPSIR_OPTIMIZED_ESP_DL
  if (yoloMissingKernel) {
    printf("[%s] Inference failed: required kernel not registered\n", kModelName);
    fflush(stdout);
    return false;
  }
#endif
#ifdef WAKEUPSIR_YOLO11N
  detector->clear_result();
  detector->postprocess();
  const auto &results = detector->get_result(frame.width, frame.height);
  boxes.assign(results.begin(), results.end());
#ifdef WAKEUPSIR_TWO_CLASS
  boxes.erase(std::remove_if(boxes.begin(), boxes.end(), [](const auto &box) {
    const float threshold = box.category == kPersonClass ? kPersonThreshold : kBedThreshold;
    return box.score < threshold;
  }), boxes.end());
#endif
#ifdef WAKEUPSIR_V2
  suppressOverlappingPersonBoxes(boxes);
  detectFaceFallback(image, boxes, elapsedMs);
#endif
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
    if (box.category >= 0 && (box.category < kClassCount
#ifdef WAKEUPSIR_V2
        || box.category == kFaceClass
#endif
        )) {
      printf("[%s] %s %.2f [%d,%d,%d,%d]\n", kModelName, className(box.category), box.score,
             box.box[0], box.box[1], box.box[2], box.box[3]);
    }
  }
  fflush(stdout);
  return true;
}

bool supportedTensors(dl::Model &candidate
#ifdef WAKEUPSIR_YOLO11N
                      , int inputSide = kInputSide, int classCount = kClassCount, int boxChannels = 64
#endif
                      ) {
#ifndef WAKEUPSIR_YOLO11N
  constexpr int inputSide = kInputSide;
#endif
  const auto &inputs = candidate.get_inputs();
  if (inputs.size() != 1 || !inputs.begin()->second || !inputs.begin()->second->data ||
      inputs.begin()->second->shape != std::vector<int>{1, inputSide, inputSide, 3} ||
      inputs.begin()->second->dtype != dl::DATA_TYPE_INT8) {
    return false;
  }
  const auto &outputs = candidate.get_outputs();
#ifdef WAKEUPSIR_YOLO11N
  for (int stage = 0; stage < 3; ++stage) {
    const int side = inputSide / (8 << stage);
    for (const auto &[prefix, channels] : {std::pair{"box", boxChannels}, std::pair{"score", classCount}}) {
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

esp_err_t sendJpeg(httpd_req_t *request, const camera_fb_t &frame) {
  httpd_resp_set_type(request, "image/jpeg");
  httpd_resp_set_hdr(request, "Cache-Control", "no-store");
  return httpd_resp_send(request, reinterpret_cast<const char *>(frame.buf), frame.len);
}

using CameraFrame = std::unique_ptr<camera_fb_t, decltype(&esp_camera_fb_return)>;

CameraFrame captureDetectionFrame() {
  // Drop the queued JPEG so the camera can supply a fresh detection frame.
  if (esp_camera_available_frames()) {
    CameraFrame queued(esp_camera_fb_get(), esp_camera_fb_return);
  }
  return CameraFrame(esp_camera_fb_get(), esp_camera_fb_return);
}

void formatDetections(const std::vector<dl::detect::result_t> &boxes, char (&json)[1400]) {
  json[0] = '[';
  size_t used = 1;
  for (const auto &box : boxes) {
    if (box.box_area() <= 0) continue;
#ifdef WAKEUPSIR_OPTIMIZED_ESP_DL
    if (!isPersonEvidence(box.category) && box.category != kBedClass) continue;
#else
    if (box.category < 0 || box.category >= kClassCount) continue;
#endif
    const int written = snprintf(json + used, sizeof(json) - used,
                                 "%s{\"label\":\"%s\",\"score\":%.3f,\"box\":[%d,%d,%d,%d]}",
                                 used == 1 ? "" : ",", className(box.category), box.score,
                                 box.box[0], box.box[1], box.box[2], box.box[3]);
    if (written < 0 || static_cast<size_t>(written) >= sizeof(json) - used - 1) break;
    used += written;
  }
  json[used++] = ']';
  json[used] = '\0';
}

esp_err_t sendDetection(httpd_req_t *request, const camera_fb_t &frame,
                        const std::vector<dl::detect::result_t> &boxes, unsigned elapsedMs) {
  char json[1400];
  formatDetections(boxes, json);
  char duration[16];
  snprintf(duration, sizeof(duration), "%u", elapsedMs);
  httpd_resp_set_hdr(request, "X-Detections", json);
  httpd_resp_set_hdr(request, "X-Inference-Ms", duration);
  return sendJpeg(request, frame);
}

#ifdef WAKEUPSIR_OPTIMIZED_ESP_DL
struct SeriesFrame {
  std::unique_ptr<uint8_t, decltype(&heap_caps_free)> buf{nullptr, heap_caps_free};
  camera_fb_t fb{};
  std::vector<dl::detect::result_t> detections;
  unsigned inferenceMs = 0;
  bool attempted = false;
  bool inferred = false;
};

enum class SeriesMode { Summary, PersonGallery, FullGallery };

// Send a JSON manifest followed by the original JPEGs in capture order.
template <size_t Count>
esp_err_t sendSeriesGallery(httpd_req_t *request, const SeriesFrame (&frames)[Count], const char *summary) {
  httpd_resp_set_type(request, "application/octet-stream");
  httpd_resp_set_hdr(request, "Cache-Control", "no-store");
  const auto sendText = [request](const char *value) {
    return httpd_resp_sendstr_chunk(request, value);
  };
  if (sendText("{\"series\":") != ESP_OK || sendText(summary) != ESP_OK ||
      sendText(",\"frames\":[") != ESP_OK) return ESP_FAIL;

  char prefix[128];
  char json[1400];
  for (size_t index = 0; index < Count; ++index) {
    const auto &frame = frames[index];
    snprintf(prefix, sizeof(prefix), "%s{\"bytes\":%zu,\"inferenceMs\":%u,\"attempted\":%s,\"inferred\":%s,\"boxes\":",
             index == 0 ? "" : ",", frame.fb.len, frame.inferenceMs,
             frame.attempted ? "true" : "false", frame.inferred ? "true" : "false");
    formatDetections(frame.detections, json);
    if (sendText(prefix) != ESP_OK || sendText(json) != ESP_OK || sendText("}") != ESP_OK) return ESP_FAIL;
  }
  if (sendText("]}\n") != ESP_OK) return ESP_FAIL;

  for (const auto &frame : frames) {
    const esp_err_t result = httpd_resp_send_chunk(
        request, reinterpret_cast<const char *>(frame.fb.buf), frame.fb.len);
    if (result != ESP_OK) return result;
  }
  return httpd_resp_send_chunk(request, nullptr, 0);
}

struct SeriesTrack {
  int category;
  float sum[4];
  float weight;
  float scoreSum;
  unsigned votes;
  int lastSample;

  void average(int out[4]) const {
    for (int i = 0; i < 4; ++i) out[i] = static_cast<int>(sum[i] / weight + 0.5f);
  }
};

float boxIoU(const int a[4], const std::vector<int> &b) {
  const float inter = boxIntersectionArea(a, b.data());
  const float areaA = static_cast<float>(a[2] - a[0]) * (a[3] - a[1]);
  const float areaB = static_cast<float>(b[2] - b[0]) * (b[3] - b[1]);
  const float uni = areaA + areaB - inter;
  return uni > 0 ? inter / uni : 0;
}

#ifdef WAKEUPSIR_TWO_CLASS
float personBedPrefilterThreshold() {
  const float cutoff = dl::math::inverse_sigmoid(std::min(kPersonThreshold, kBedThreshold));
  float prefilterCutoff = cutoff;
  for (const char *name : kScoreTensors) {
    const float step = DL_SCALE(model->get_output(name)->exponent);
    // ESP-DL rounds its cutoff, then uses a strict integer comparison.
    // Stay below the halfway boundary so it retains all qualifying INT8 logits.
    const float boundary = (std::ceil(cutoff / step) - 0.5f) * step;
    prefilterCutoff = std::min(prefilterCutoff, boundary - 0.0001f);
  }
  return dl::math::sigmoid(prefilterCutoff);
}

float peakPersonConfidence() {
  const auto &outputs = model->get_outputs();
  float peak = -std::numeric_limits<float>::infinity();
  for (const char *name : kScoreTensors) {
    const auto *score = outputs.at(name);
    const auto *values = static_cast<const int8_t *>(score->data);
    const int count = score->shape[1] * score->shape[2] * kClassCount;
    int8_t stagePeak = std::numeric_limits<int8_t>::min();
    for (int index = kPersonClass; index < count; index += kClassCount) {
      stagePeak = std::max(stagePeak, values[index]);
    }
    peak = std::max(peak, stagePeak * DL_SCALE(score->exponent));
  }
  return dl::math::sigmoid(peak);
}
#endif

esp_err_t detectSeries(httpd_req_t *request, SeriesMode mode) {
  constexpr unsigned kSamples = 10;
  constexpr int64_t kCapturePeriodUs = 500000;
  constexpr unsigned kConfirmVotes = 2;
  constexpr float kMatchIoU = 0.35f;
  const bool showGallery = mode != SeriesMode::Summary;

  SeriesFrame captured[kSamples];
  const int64_t started = esp_timer_get_time();
  size_t capturedBytes = 0;

  // Capture the full burst at 0.5 s intervals before running inference.
  for (unsigned sample = 0; sample < kSamples; ++sample) {
    if (sample > 0) {
      const int64_t waitUs = started + static_cast<int64_t>(sample) * kCapturePeriodUs - esp_timer_get_time();
      if (waitUs > 0) {
        vTaskDelay(pdMS_TO_TICKS((waitUs + 999) / 1000) + 1);
      }
    }
    CameraFrame frame = captureDetectionFrame();
    if (!frame || !frame->buf || !frame->len) {
      return httpd_resp_send_err(request, HTTPD_500_INTERNAL_SERVER_ERROR, "Detection series could not capture all frames");
    }
    captured[sample].buf.reset(static_cast<uint8_t *>(
        heap_caps_malloc(frame->len, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)));
    if (!captured[sample].buf) {
      return httpd_resp_send_err(request, HTTPD_500_INTERNAL_SERVER_ERROR, "No memory for detection series");
    }
    std::memcpy(captured[sample].buf.get(), frame->buf, frame->len);
    captured[sample].fb = *frame;
    captured[sample].fb.buf = captured[sample].buf.get();
    capturedBytes += frame->len;
  }
  printf("[%s] Captured %u frames: %zu bytes, %u ms\n", kModelName, kSamples, capturedBytes,
         static_cast<unsigned>((esp_timer_get_time() - started) / 1000));

  // Run inference on the captured frames and merge boxes across frames.
  std::vector<dl::detect::result_t> boxes;
  std::vector<SeriesTrack> tracks;
  unsigned personFrames = 0;
#ifdef WAKEUPSIR_V2
  unsigned faceFrames = 0;
#endif
  unsigned bedFrames = 0;
  unsigned totalInferenceMs = 0;
  unsigned representativeIndex = 0;
  unsigned representativeMs = 0;
  float bestFrameRank = -1.0f;
#ifdef WAKEUPSIR_TWO_CLASS
  float peakPersonRaw = 0;
#endif

  constexpr unsigned kAbsentChecks = 3;
  unsigned validSamples = 0;
  bool earlyExit = false;
  for (unsigned sample = 0; sample < kSamples; ++sample) {
    if (sample > 0) {
      vTaskDelay(2);
    }
    unsigned elapsedMs = 0;
    captured[sample].attempted = true;
    if (!detect(captured[sample].fb, boxes, elapsedMs)) {
      printf("[%s] Skipping frame %u/%u (decode/inference failed)\n", kModelName, sample + 1, kSamples);
      continue;
    }
    ++validSamples;
    totalInferenceMs += elapsedMs;
#ifdef WAKEUPSIR_TWO_CLASS
    peakPersonRaw = std::max(peakPersonRaw, peakPersonConfidence());
#endif

    float personScore = 0;
    float bedScore = 0;
    for (const auto &box : boxes) {
      if ((!isPersonEvidence(box.category) && box.category != kBedClass) || box.box.size() < 4 || box.box_area() <= 0) {
        continue;
      }
      if (isPersonEvidence(box.category)) {
        personScore = std::max(personScore, box.score);
      } else {
        bedScore = std::max(bedScore, box.score);
      }

      SeriesTrack *match = nullptr;
#ifdef WAKEUPSIR_V2
      SeriesTrack *personOverlapMatch = nullptr;
      float bestPersonOverlapIoU = 0;
#endif
      float bestIoU = kMatchIoU;
      for (auto &track : tracks) {
        if (track.category != box.category || track.lastSample == static_cast<int>(sample)) continue;
        int mean[4];
        track.average(mean);
        const float iou = boxIoU(mean, box.box);
        if (iou >= bestIoU) {
          bestIoU = iou;
          match = &track;
        }
#ifdef WAKEUPSIR_V2
        if (box.category == kPersonClass && iou > bestPersonOverlapIoU &&
            samePersonBoxes(mean, box.box.data())) {
          bestPersonOverlapIoU = iou;
          personOverlapMatch = &track;
        }
#endif
      }
#ifdef WAKEUPSIR_V2
      if (!match) match = personOverlapMatch;
#endif
      if (!match) {
        tracks.push_back(SeriesTrack{box.category, {0, 0, 0, 0}, 0, 0, 0, -1});
        match = &tracks.back();
      }
      for (int i = 0; i < 4; ++i) match->sum[i] += box.score * box.box[i];
      match->weight += box.score;
      match->scoreSum += box.score;
      ++match->votes;
      match->lastSample = static_cast<int>(sample);
    }
    if (personScore > 0) ++personFrames;
#ifdef WAKEUPSIR_V2
    if (std::any_of(boxes.begin(), boxes.end(), [](const auto &box) { return box.category == kFaceClass; })) {
      ++faceFrames;
    }
#endif
    if (bedScore > 0) ++bedFrames;

    // Prefer the strongest person frame, otherwise the strongest bed frame, otherwise the latest frame.
    const float frameRank = personScore > 0 ? (2.0f + personScore) : (bedScore > 0 ? (1.0f + bedScore) : 0.0f);
    if (frameRank >= bestFrameRank) {
      bestFrameRank = frameRank;
      representativeIndex = sample;
      representativeMs = elapsedMs;
    }

    if (showGallery) {
      captured[sample].detections = std::move(boxes);
      captured[sample].inferenceMs = elapsedMs;
      captured[sample].inferred = true;
    }

    if (mode != SeriesMode::FullGallery && sample + 1 < kSamples) {
      // Two matching person or face detections, or three valid frames without either.
      const bool personConfirmed = std::any_of(tracks.begin(), tracks.end(), [](const auto &track) {
        return isPersonEvidence(track.category) && track.votes >= kConfirmVotes;
      });
      const bool personMissed = validSamples >= kAbsentChecks && personFrames == 0;
      if (personConfirmed || personMissed) {
        earlyExit = true;
        printf("[%s] Early exit after %u/%u frames (person=%u, bed=%u)\n",
               kModelName, validSamples, kSamples, personFrames, bedFrames);
        break;
      }
    }
  }

  if (!showGallery && validSamples == 0) {
    return httpd_resp_send_err(request, HTTPD_500_INTERNAL_SERVER_ERROR, "Detection series inference failed");
  }

  std::sort(tracks.begin(), tracks.end(), [](const SeriesTrack &a, const SeriesTrack &b) {
    if (a.votes != b.votes) return a.votes > b.votes;
    return (a.scoreSum / a.votes) > (b.scoreSum / b.votes);
  });

  char json[1400] = "[";
  size_t used = 1;
  bool personConfirmed = false;
  bool bedConfirmed = false;
  for (const auto &track : tracks) {
    int mean[4];
    track.average(mean);
    const float avgScore = track.scoreSum / track.votes;
    if (track.votes >= kConfirmVotes) {
      if (isPersonEvidence(track.category)) personConfirmed = true;
      if (track.category == kBedClass) bedConfirmed = true;
    }
    const int written = snprintf(json + used, sizeof(json) - used,
                                 "%s{\"label\":\"%s\",\"score\":%.3f,\"votes\":%u,\"box\":[%d,%d,%d,%d]}",
                                 used == 1 ? "" : ",", className(track.category), avgScore, track.votes,
                                 mean[0], mean[1], mean[2], mean[3]);
    if (written < 0 || static_cast<size_t>(written) >= sizeof(json) - used - 1) break;
    used += written;
  }
  json[used++] = ']';
  json[used] = '\0';

  char duration[16];
  snprintf(duration, sizeof(duration), "%u", representativeMs);
  char summary[352];
  snprintf(summary, sizeof(summary),
           "{\"model\":\"%s\",\"samples\":%u,\"captured\":%u,\"earlyExit\":%s,"
           "\"personFrames\":%u,\"bedFrames\":%u,"
           "\"personConfirmed\":%s,\"bedConfirmed\":%s,\"avgInferenceMs\":%u,"
#ifdef WAKEUPSIR_TWO_CLASS
           "\"peakPersonRaw\":%.4f,"
#endif
#ifdef WAKEUPSIR_V2
           "\"faceFrames\":%u,"
#endif
           "\"durationMs\":%u,\"representative\":%u}",
           kModelName, validSamples, kSamples, earlyExit ? "true" : "false",
           personFrames, bedFrames,
           personConfirmed ? "true" : "false", bedConfirmed ? "true" : "false",
           validSamples ? totalInferenceMs / validSamples : 0,
#ifdef WAKEUPSIR_TWO_CLASS
           peakPersonRaw,
#endif
#ifdef WAKEUPSIR_V2
           faceFrames,
#endif
           static_cast<unsigned>((esp_timer_get_time() - started) / 1000),
           representativeIndex + 1);
  if (showGallery) {
    return sendSeriesGallery(request, captured, summary);
  }
  httpd_resp_set_hdr(request, "X-Detections", json);
  httpd_resp_set_hdr(request, "X-Inference-Ms", duration);
  httpd_resp_set_hdr(request, "X-Detection-Series", summary);
  return sendJpeg(request, captured[representativeIndex].fb);
}
#endif
}  // namespace

bool startObjectDetector(camera_fb_t *sample, unsigned &elapsedMs) {
  if (!sample) {
    printf("[%s] No startup JPEG\n", kModelName);
    return false;
  }
  const size_t freePsram = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
#ifdef WAKEUPSIR_YOLO11N_640
  // The 640 model's activations and weights do not fit together in 8 MiB of PSRAM.
  const bool copyParameters = false;
#else
  const bool copyParameters = heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM) >= 7 * 1024 * 1024;
#endif
  printf("[%s] Loading INT8 %d model; weights in %s; free PSRAM %zu bytes\n", kModelName,
         kInputSide, copyParameters ? "PSRAM" : "flash", freePsram);
  fflush(stdout);
#ifndef WAKEUPSIR_OPTIMIZED_ESP_DL
  registerYoloOperators();
#endif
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
#ifdef WAKEUPSIR_TWO_CLASS
  const float prefilterThreshold = personBedPrefilterThreshold();
#else
  const float prefilterThreshold = kThreshold;
#endif
  detector = std::make_unique<dl::detect::yolo11PostProcessor>(
      model.get(), preprocessor.get(), prefilterThreshold, 0.7f, kMaxDetections, stages);
#ifdef WAKEUPSIR_V2
  auto faceCandidate = std::make_unique<dl::Model>(wakeupsir_face_model, fbs::MODEL_LOCATION_IN_FLASH_RODATA,
                                                  0, dl::MEMORY_MANAGER_GREEDY, nullptr, false);
  if (supportedTensors(*faceCandidate, 224, 1, 4)) {
    faceModel = std::move(faceCandidate);
    faceModel->minimize();
    facePreprocessor = std::make_unique<dl::image::ImagePreprocessor>(
        faceModel.get(), std::array<float, 3>{0, 0, 0}, std::array<float, 3>{255, 255, 255});
    facePreprocessor->enable_letterbox({114, 114, 114});
    faceDetector = std::make_unique<dl::detect::ESPDetPostProcessor>(
        faceModel.get(), facePreprocessor.get(), 0.5f, 0.7f, kMaxDetections, stages);
    printf("[%s] ESPDet-Pico 224 face fallback ready; free PSRAM %zu bytes\n",
           kModelName, heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
  } else {
    printf("[%s] ESPDet-Pico 224 face fallback unavailable: incompatible model tensors\n", kModelName);
  }
#endif
#else
  detector = std::make_unique<YOLO26>(model.get(), kMaxDetections, kThreshold);
#endif
  elapsedMs = 0;
  return true;
}

esp_err_t handleDetectionPreview(httpd_req_t *request) {
  CameraFrame frame(esp_camera_fb_get(), esp_camera_fb_return);
  if (!frame) return httpd_resp_send_err(request, HTTPD_500_INTERNAL_SERVER_ERROR, "Camera frame unavailable");
  return sendJpeg(request, *frame);
}

esp_err_t handleObjectDetection(httpd_req_t *request) {
#ifdef WAKEUPSIR_OPTIMIZED_ESP_DL
  char query[24];
  char series[7];
  if (httpd_req_get_url_query_str(request, query, sizeof(query)) == ESP_OK &&
      httpd_query_key_value(query, "series", series, sizeof(series)) == ESP_OK) {
    if (std::strcmp(series, "person") == 0) return detectSeries(request, SeriesMode::PersonGallery);
    if (std::strcmp(series, "all") == 0) return detectSeries(request, SeriesMode::FullGallery);
    if (std::strcmp(series, "1") == 0) return detectSeries(request, SeriesMode::Summary);
  }
#endif
  CameraFrame frame = captureDetectionFrame();
  std::vector<dl::detect::result_t> boxes;
  unsigned elapsedMs = 0;
  if (!frame || !detect(*frame, boxes, elapsedMs)) {
    return httpd_resp_send_err(request, HTTPD_500_INTERNAL_SERVER_ERROR, "Camera inference failed");
  }
  return sendDetection(request, *frame, boxes, elapsedMs);
}
