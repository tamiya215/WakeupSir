#ifdef WAKEUPSIR_OPTIMIZED_ESP_DL
#include <cstdio>
#include <cstring>
#include <esp_check.h>
#include <esp_chip_info.h>
#include <esp_event.h>
#include <esp_flash.h>
#include <esp_netif.h>
#include <esp_timer.h>
#include <esp_wifi.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <nvs_flash.h>
#else
#include <Arduino.h>
#endif
#include <esp_camera.h>
#include <esp_heap_caps.h>
#include <esp_psram.h>
#ifdef WAKEUPSIR_USB_PREVIEW
#include <mbedtls/base64.h>
#else
#ifndef WAKEUPSIR_OPTIMIZED_ESP_DL
#include <WiFi.h>
#endif
#include <atomic>
#include <esp_http_server.h>
#include <esp_random.h>
#endif
#ifdef WAKEUPSIR_OBJECT_DETECTION
#include "yolo26/preview.hpp"
#include "yolo26/alarm.hpp"
#endif

namespace {
#ifdef WAKEUPSIR_OPTIMIZED_ESP_DL
uint32_t millis() {
  return esp_timer_get_time() / 1000;
}

void delay(unsigned ms) {
  vTaskDelay(pdMS_TO_TICKS(ms));
}

bool psramFound() {
  return esp_psram_is_initialized();
}

#endif

constexpr size_t kMiB = 1024UL * 1024;
constexpr size_t kExpectedFlash = 16 * kMiB;
constexpr size_t kExpectedPsram = 8 * kMiB;
constexpr size_t kTestBytes = 4 * kMiB;
constexpr uint32_t kPsramCaps = MALLOC_CAP_SPIRAM | MALLOC_CAP_32BIT;
#if defined(WAKEUPSIR_OBJECT_DETECTION) && !defined(WAKEUPSIR_YOLO11N_640) && !defined(WAKEUPSIR_YOLO11N_416)
constexpr size_t kWidth = 320;
constexpr size_t kHeight = 240;
#else
constexpr size_t kWidth = 640;
constexpr size_t kHeight = 480;
#endif
#ifdef WAKEUPSIR_OBJECT_DETECTION
#ifdef WAKEUPSIR_OPTIMIZED_ESP_DL
constexpr char kAccessPoint[] = "WakeupSir-YOLO11n-Opt";
#elif defined(WAKEUPSIR_YOLO11N)
constexpr char kAccessPoint[] = "WakeupSir-YOLO11n";
#else
constexpr char kAccessPoint[] = "WakeupSir-YOLO26";
#endif
#endif
#ifdef WAKEUPSIR_USB_PREVIEW
bool usbPreviewReady = false;
#elif !defined(WAKEUPSIR_OBJECT_DETECTION)
constexpr char kAccessPoint[] = "WakeupSir-Camera";

constexpr char kPreviewHtml[] = R"HTML(<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>WakeupSir 카메라</title>
<style>
body{font:1rem system-ui,sans-serif;margin:2rem auto;padding:0 1rem;max-width:80rem;color:#eef2f4;background:#15191d}
header{display:flex;align-items:baseline;justify-content:space-between;gap:1rem}
h1{font-size:1.2rem}p{color:#b5c5d0}img{display:block;width:100%;aspect-ratio:4/3;object-fit:contain;background:#080a0c}
</style>
<header><h1>WakeupSir 카메라</h1><p id="rate" role="status">640 × 480 · 연결 중</p></header>
<img id="preview" alt="WakeupSir 실시간 영상">
<script>
const rate = document.querySelector('#rate');
const preview = document.querySelector('#preview');
preview.src = 'http://' + location.hostname + ':81/stream';
async function updateRate() {
  try {
    const response = await fetch('/fps', {cache: 'no-store'});
    if (!response.ok) throw new Error(response.status);
    const fps = Number(await response.text());
    rate.textContent = '640 × 480 · ' + (fps ? '전송 ' + fps.toFixed(1) + ' fps' : '프레임 대기 중');
  } catch {
    rate.textContent = '연결 끊김';
  }
  setTimeout(updateRate, 1000);
}
updateRate();
</script></html>)HTML";
#endif
#ifndef WAKEUPSIR_USB_PREVIEW
constexpr char kBoundary[] = "\r\n--wakeupsir-frame\r\n";
std::atomic<unsigned> streamFpsTenths{0};
std::atomic<uint32_t> streamGeneration{0};
#ifdef WAKEUPSIR_OBJECT_DETECTION
std::atomic<bool> inferenceActive{false};
#endif
#endif

const char *psramResult = "PENDING";
bool boardMatches = false;

bool startCamera() {
  if (!psramFound()) {
    puts("[Camera] SKIP: PSRAM unavailable");
    return false;
  }

  // ESP32-S3-EYE pin map verified on this board at QVGA.
  camera_config_t config{};
  config.pin_pwdn = -1;
  config.pin_reset = -1;
  config.pin_xclk = 15;
  config.pin_sccb_sda = 4;
  config.pin_sccb_scl = 5;
  config.pin_d0 = 11;
  config.pin_d1 = 9;
  config.pin_d2 = 8;
  config.pin_d3 = 10;
  config.pin_d4 = 12;
  config.pin_d5 = 18;
  config.pin_d6 = 17;
  config.pin_d7 = 16;
  config.pin_vsync = 6;
  config.pin_href = 7;
  config.pin_pclk = 13;
  config.xclk_freq_hz = 20000000;
  config.ledc_timer = LEDC_TIMER_0;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.pixel_format = PIXFORMAT_JPEG;
#if defined(WAKEUPSIR_OBJECT_DETECTION) && !defined(WAKEUPSIR_YOLO11N_640) && !defined(WAKEUPSIR_YOLO11N_416)
  config.frame_size = FRAMESIZE_QVGA;
  config.jpeg_buffer_size = 96 * 1024;
#else
  config.frame_size = FRAMESIZE_VGA;
  // VGA's automatically sized buffer overflowed with this sensor's JPEG output.
  config.jpeg_buffer_size = 192 * 1024;
#endif
  config.fb_count = 2;
  config.grab_mode = CAMERA_GRAB_LATEST;
#ifdef WAKEUPSIR_USB_PREVIEW
  config.jpeg_quality = 30;
#else
  config.jpeg_quality = 12;
#endif
  config.fb_location = CAMERA_FB_IN_PSRAM;

  const esp_err_t result = esp_camera_init(&config);
  if (result != ESP_OK) {
    printf("[Camera] Initialization failed (%s, 0x%x)\n", esp_err_to_name(result),
           static_cast<unsigned>(result));
    return false;
  }

  const sensor_t *sensor = esp_camera_sensor_get();
  const unsigned pid = sensor ? sensor->id.PID : 0;
  printf("[Camera] Sensor PID 0x%04x (expected OV3660 PID 0x%04x)\n", pid,
         static_cast<unsigned>(OV3660_PID));
  if (pid != OV3660_PID) {
    esp_camera_deinit();
    return false;
  }
  return true;
}

bool isPreviewJpeg(const camera_fb_t &frame) {
  return frame.width == kWidth && frame.height == kHeight && frame.format == PIXFORMAT_JPEG &&
         frame.buf && frame.len >= 4 && frame.buf[0] == 0xff && frame.buf[1] == 0xd8 &&
         frame.buf[frame.len - 2] == 0xff && frame.buf[frame.len - 1] == 0xd9;
}

bool measureCamera() {
  const uint32_t start = millis();
  unsigned frames = 0;
  unsigned invalid = 0;
  while (millis() - start < 1000) {
    camera_fb_t *frame = esp_camera_fb_get();
    if (frame && isPreviewJpeg(*frame)) {
      ++frames;
    } else {
      ++invalid;
    }
    if (frame) {
      esp_camera_fb_return(frame);
    }
  }
  const uint32_t duration = millis() - start;
  printf("[Camera] %zux%zu capture %s: %.1f fps, %u valid, %u failed, %lu ms\n",
         kWidth, kHeight, frames ? "PASS" : "FAIL", frames * 1000.0 / duration,
         frames, invalid, static_cast<unsigned long>(duration));
  return frames != 0;
}

#ifdef WAKEUPSIR_USB_PREVIEW
void startPreview() {
  // The SDK console mirrors stdout to the board's USB Serial/JTAG port.
  puts("[Preview] USB stream starting");
  usbPreviewReady = true;
}

void serveUsbFrame() {
  delay(1000);
  camera_fb_t *frame = esp_camera_fb_get();
  if (frame && isPreviewJpeg(*frame)) {
    constexpr size_t chunkSize = 48;
    unsigned char encoded[65];
    printf("WSJPEG %zu\n", frame->len);
    for (size_t offset = 0; offset < frame->len; offset += chunkSize) {
      const size_t size = min(chunkSize, frame->len - offset);
      size_t encodedSize = 0;
      if (mbedtls_base64_encode(encoded, sizeof(encoded), &encodedSize, frame->buf + offset, size) != 0) {
        break;
      }
      fwrite(encoded, 1, encodedSize, stdout);
      putchar('\n');
    }
    puts("WSEND");
    fflush(stdout);
  }
  if (frame) {
    esp_camera_fb_return(frame);
  }
}
#else
esp_err_t previewPage(httpd_req_t *request) {
  // Release the previous page's synchronous stream, even if its socket is still open.
  streamGeneration.fetch_add(1);
  httpd_resp_set_type(request, "text/html; charset=utf-8");
  httpd_resp_set_hdr(request, "Cache-Control", "no-store");
#ifdef WAKEUPSIR_OBJECT_DETECTION
  if (std::strcmp(request->uri, "/alarm") == 0) {
    return httpd_resp_send(request, kAlarmPage, sizeof(kAlarmPage) - 1);
  }
  return httpd_resp_send(request, kDetectionPage, sizeof(kDetectionPage) - 1);
#else
  return httpd_resp_send(request, kPreviewHtml, sizeof(kPreviewHtml) - 1);
#endif
}

esp_err_t previewFps(httpd_req_t *request) {
  const unsigned fps = streamFpsTenths.load();
  char text[16];
  snprintf(text, sizeof(text), "%u.%u", fps / 10, fps % 10);
  httpd_resp_set_type(request, "text/plain");
  httpd_resp_set_hdr(request, "Cache-Control", "no-store");
  return httpd_resp_sendstr(request, text);
}

esp_err_t sendFrame(httpd_req_t *request, const camera_fb_t &frame) {
  char header[80];
  const int length = snprintf(header, sizeof(header),
                              "Content-Type: image/jpeg\r\nContent-Length: %zu\r\n\r\n", frame.len);
  esp_err_t result = httpd_resp_send_chunk(request, kBoundary, sizeof(kBoundary) - 1);
  if (result == ESP_OK) {
    result = httpd_resp_send_chunk(request, header, length);
  }
  if (result == ESP_OK) {
    result = httpd_resp_send_chunk(request, reinterpret_cast<const char *>(frame.buf), frame.len);
  }
  return result;
}

esp_err_t previewStream(httpd_req_t *request) {
  const uint32_t generation = streamGeneration.load();
  httpd_resp_set_hdr(request, "Cache-Control", "no-store");
  httpd_resp_set_hdr(request, "Connection", "close");
  esp_err_t result = httpd_resp_set_type(request, "multipart/x-mixed-replace; boundary=wakeupsir-frame");
  unsigned frames = 0;
  unsigned missedFrames = 0;
  uint32_t windowStart = millis();
  while (result == ESP_OK && missedFrames < 3 && generation == streamGeneration.load()) {
#ifdef WAKEUPSIR_OBJECT_DETECTION
    if (inferenceActive.load()) {
      streamFpsTenths.store(0);
      frames = 0;
      windowStart = millis();
      delay(25);
      continue;
    }
#endif
    camera_fb_t *frame = esp_camera_fb_get();
    const bool valid = frame && isPreviewJpeg(*frame);
    if (valid) {
      missedFrames = 0;
      result = sendFrame(request, *frame);
      if (result == ESP_OK) {
        ++frames;
      }
    } else {
      ++missedFrames;
    }
    if (frame) {
      esp_camera_fb_return(frame);
    }

    const uint32_t now = millis();
    const uint32_t duration = now - windowStart;
    if (duration >= 1000) {
      streamFpsTenths.store(frames * 10000U / duration);
      windowStart = now;
      frames = 0;
    }
  }
  streamFpsTenths.store(0);
  if (result == ESP_OK && generation == streamGeneration.load()) {
    httpd_resp_send_chunk(request, nullptr, 0);
  }
  return ESP_FAIL;  // Close the stream socket and let the server accept the next viewer.
}

#ifdef WAKEUPSIR_OBJECT_DETECTION
esp_err_t detectWithPreviewPaused(httpd_req_t *request) {
  inferenceActive.store(true);
  const esp_err_t result = handleObjectDetection(request);
  inferenceActive.store(false);
  return result;
}
#endif

bool startPreviewServers() {
  httpd_handle_t pageServer = nullptr;
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  httpd_config_t streamConfig = config;
  // A multipart stream keeps its server task busy until the client disconnects.
  ++streamConfig.server_port;
  ++streamConfig.ctrl_port;
  streamConfig.send_wait_timeout = 2;
  httpd_uri_t page{};
  page.uri = "/";
  page.method = HTTP_GET;
  page.handler = previewPage;
#ifdef WAKEUPSIR_OBJECT_DETECTION
  // The SDK monitors the CPU0 idle task. Run synchronous inference on CPU1.
  config.core_id = 1;
  config.stack_size = 12 * 1024;
  httpd_uri_t alarm = page;
  alarm.uri = "/alarm";
  httpd_uri_t detection = page;
  detection.uri = "/detect";
  detection.handler = detectWithPreviewPaused;
  httpd_uri_t snapshot = page;
  snapshot.uri = "/image";
  snapshot.handler = handleDetectionPreview;
#endif
  httpd_handle_t streamServer = nullptr;
  httpd_uri_t fps = page;
  fps.uri = "/fps";
  fps.handler = previewFps;
  httpd_uri_t stream = page;
  stream.uri = "/stream";
  stream.handler = previewStream;

  if (httpd_start(&pageServer, &config) != ESP_OK) {
    return false;
  }
  if (httpd_register_uri_handler(pageServer, &page) == ESP_OK &&
      httpd_register_uri_handler(pageServer, &fps) == ESP_OK &&
#ifdef WAKEUPSIR_OBJECT_DETECTION
      httpd_register_uri_handler(pageServer, &detection) == ESP_OK &&
      httpd_register_uri_handler(pageServer, &alarm) == ESP_OK &&
      httpd_register_uri_handler(pageServer, &snapshot) == ESP_OK &&
#endif
      httpd_start(&streamServer, &streamConfig) == ESP_OK &&
      httpd_register_uri_handler(streamServer, &stream) == ESP_OK) {
    return true;
  }
  if (streamServer) {
    httpd_stop(streamServer);
  }
  httpd_stop(pageServer);
  return false;
}

#ifdef WAKEUPSIR_OPTIMIZED_ESP_DL
esp_err_t startOptimizedAccessPoint(char (&password)[64]) {
  constexpr char tag[] = "WakeupSir AP";
  ESP_RETURN_ON_ERROR(nvs_flash_init(), tag, "NVS init failed");
  ESP_RETURN_ON_ERROR(esp_netif_init(), tag, "Network init failed");
  ESP_RETURN_ON_ERROR(esp_event_loop_create_default(), tag, "Event loop init failed");
  if (!esp_netif_create_default_wifi_ap()) return ESP_FAIL;
  wifi_init_config_t init = WIFI_INIT_CONFIG_DEFAULT();
  ESP_RETURN_ON_ERROR(esp_wifi_init(&init), tag, "Wi-Fi init failed");
  ESP_RETURN_ON_ERROR(esp_wifi_set_storage(WIFI_STORAGE_RAM), tag, "Wi-Fi storage setup failed");
  constexpr char configuredPassword[] = CONFIG_WAKEUPSIR_AP_PASSWORD;
  static_assert(sizeof(configuredPassword) == 1 ||
                (sizeof(configuredPassword) >= 9 && sizeof(configuredPassword) <= sizeof(password)),
                "Set a Wi-Fi password with 8 to 63 bytes");
  if (configuredPassword[0]) {
    std::memcpy(password, configuredPassword, sizeof(configuredPassword));
  } else {
    // Enable the RF entropy source before generating the AP password.
    ESP_RETURN_ON_ERROR(esp_wifi_set_mode(WIFI_MODE_STA), tag, "Wi-Fi station mode failed");
    ESP_RETURN_ON_ERROR(esp_wifi_start(), tag, "Wi-Fi radio start failed");
    snprintf(password, sizeof(password), "%08lx%08lx", static_cast<unsigned long>(esp_random()),
             static_cast<unsigned long>(esp_random()));
    ESP_RETURN_ON_ERROR(esp_wifi_stop(), tag, "Wi-Fi station stop failed");
  }
  ESP_RETURN_ON_ERROR(esp_wifi_set_mode(WIFI_MODE_AP), tag, "Wi-Fi AP mode failed");
  wifi_config_t config{};
  std::memcpy(config.ap.ssid, kAccessPoint, sizeof(kAccessPoint));
  std::memcpy(config.ap.password, password, std::strlen(password) + 1);
  config.ap.ssid_len = sizeof(kAccessPoint) - 1;
  config.ap.channel = 1;
  config.ap.authmode = WIFI_AUTH_WPA2_PSK;
  config.ap.max_connection = 1;
  ESP_RETURN_ON_ERROR(esp_wifi_set_config(WIFI_IF_AP, &config), tag, "Wi-Fi AP config failed");
  return esp_wifi_start();
}
#endif

void startPreview() {
#ifndef WAKEUPSIR_OPTIMIZED_ESP_DL
  if (!WiFi.mode(WIFI_AP)) {
    puts("[Preview] Wi-Fi AP mode failed");
    return;
  }
#endif
#ifdef WAKEUPSIR_OPTIMIZED_ESP_DL
  char password[64];
  bool ready = startOptimizedAccessPoint(password) == ESP_OK;
#else
  char password[17];
  snprintf(password, sizeof(password), "%08lx%08lx", static_cast<unsigned long>(esp_random()),
           static_cast<unsigned long>(esp_random()));
  bool ready = WiFi.softAP(kAccessPoint, password, 1, false, 1);
#endif
#ifdef WAKEUPSIR_OBJECT_DETECTION
  unsigned startupInferenceMs = 0;
  if (ready) {
    camera_fb_t *frame = esp_camera_fb_get();
    ready = frame && isPreviewJpeg(*frame) && startObjectDetector(frame, startupInferenceMs);
    if (frame) esp_camera_fb_return(frame);
  }
#endif
  if (!ready || !startPreviewServers()) {
#ifdef WAKEUPSIR_OPTIMIZED_ESP_DL
    esp_wifi_stop();
#else
    WiFi.mode(WIFI_OFF);
#endif
    puts("[Preview] Failed to start local preview");
    return;
  }
#ifdef WAKEUPSIR_OPTIMIZED_ESP_DL
  printf("[YOLO11n] Startup model inference: %u ms\n"
           "[Preview] Wi-Fi: %s\n[Preview] Password: %s\n[Preview] URL: http://192.168.4.1/\n",
           startupInferenceMs, kAccessPoint, password);
#else
  printf("[Preview] Wi-Fi: %s\n[Preview] Password: %s\n[Preview] URL: http://%s/\n",
         kAccessPoint, password, WiFi.softAPIP().toString().c_str());
#endif
}
#endif

const char *testPsram() {
  if (!psramFound()) {
    return "FAIL (PSRAM not detected)";
  }

  auto *buffer = static_cast<uint32_t *>(heap_caps_malloc(kTestBytes, kPsramCaps));
  if (buffer == nullptr) {
    return "FAIL (PSRAM allocation failed)";
  }

  // Volatile accesses ensure that the readback actually loads each word.
  volatile uint32_t *words = buffer;
  constexpr size_t wordCount = kTestBytes / sizeof(uint32_t);
  constexpr uint32_t patterns[] = {0xA5A5A5A5, 0x5A5A5A5A};
  for (uint32_t pattern : patterns) {
    for (size_t i = 0; i < wordCount; ++i) {
      words[i] = static_cast<uint32_t>(i) ^ pattern;
    }
    for (size_t i = 0; i < wordCount; ++i) {
      const uint32_t expected = static_cast<uint32_t>(i) ^ pattern;
      const uint32_t actual = words[i];
      if (actual != expected) {
        printf("PSRAM mismatch at byte %lu, expected %08lx, read %08lx\n",
               static_cast<unsigned long>(i * sizeof(uint32_t)),
               static_cast<unsigned long>(expected), static_cast<unsigned long>(actual));
        heap_caps_free(buffer);
        return "FAIL (readback mismatch)";
      }
    }
  }

  heap_caps_free(buffer);
  return "PASS (4 MiB, two write/read patterns)";
}

void printReport() {
  printf("[WakeupSir] uptime=%lu ms board=%s\n", static_cast<unsigned long>(millis()),
         boardMatches ? "PASS" : "FAIL (unexpected chip or memory size)");
#ifdef WAKEUPSIR_OPTIMIZED_ESP_DL
  esp_chip_info_t chip{};
  esp_chip_info(&chip);
  printf("Chip: ESP32-S3 rev %u.%u, %u cores, %u MHz\n",
         chip.revision / 100U, chip.revision % 100U, static_cast<unsigned>(chip.cores),
         CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);
  printf("[YOLO11n] ESP-DL 3.3.17, data cache %u KiB\n", CONFIG_ESP32S3_DATA_CACHE_SIZE / 1024U);
  uint32_t flashBytes = 0;
  esp_flash_get_size(nullptr, &flashBytes);
  printf("Flash: %lu bytes\n", static_cast<unsigned long>(flashBytes));
#else
  const unsigned revision = ESP.getChipRevision();
  printf("Chip: %s rev %u.%u, %u cores, %lu MHz\n", ESP.getChipModel(),
         revision / 100, revision % 100, static_cast<unsigned>(ESP.getChipCores()),
         static_cast<unsigned long>(ESP.getCpuFreqMHz()));
  printf("Flash: %lu bytes\n", static_cast<unsigned long>(ESP.getFlashChipSize()));
#endif
  printf("PSRAM: %zu bytes, free %lu bytes, largest block %zu bytes\n",
         esp_psram_get_size(), static_cast<unsigned long>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)),
         heap_caps_get_largest_free_block(kPsramCaps));
  printf("PSRAM read/write: %s\n", psramResult);
  fflush(stdout);
}
}  // namespace

#ifdef WAKEUPSIR_OPTIMIZED_ESP_DL
extern "C" void app_main() {
#else
void setup() {
#endif
  // The SDK console mirrors stdout to the built-in USB Serial/JTAG port.
  puts("[WakeupSir] Starting PSRAM diagnostic");
  fflush(stdout);
#ifdef WAKEUPSIR_OPTIMIZED_ESP_DL
  uint32_t flashBytes = 0;
  boardMatches = esp_flash_get_size(nullptr, &flashBytes) == ESP_OK &&
                 flashBytes == kExpectedFlash && esp_psram_get_size() == kExpectedPsram;
#else
  boardMatches = strcmp(ESP.getChipModel(), "ESP32-S3") == 0 &&
                 ESP.getFlashChipSize() == kExpectedFlash &&
                 esp_psram_get_size() == kExpectedPsram;
#endif
  psramResult = testPsram();
  printReport();
  printf("[Camera] Starting OV3660 %zux%zu JPEG capture\n", kWidth, kHeight);
  fflush(stdout);
  if (startCamera() && measureCamera()) {
    startPreview();
  }
  fflush(stdout);
}

#ifndef WAKEUPSIR_OPTIMIZED_ESP_DL
void loop() {
#ifdef WAKEUPSIR_USB_PREVIEW
  if (usbPreviewReady) {
    serveUsbFrame();
    return;
  }
#endif
  delay(1000);
}
#endif
