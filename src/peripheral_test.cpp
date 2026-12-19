#include <Arduino.h>

#if defined(WAKEUPSIR_BUTTON_TEST) || defined(WAKEUPSIR_SPEAKER_TEST)

namespace {
constexpr int kButtonPin = 14;
constexpr uint32_t kDebounceMs = 25;
bool lastRawPressed;
bool stablePressed;
uint32_t rawChangedAt;

void startButton() {
  pinMode(kButtonPin, INPUT_PULLUP);
  lastRawPressed = stablePressed = digitalRead(kButtonPin) == LOW;
  rawChangedAt = millis();
}

bool updateButton(uint32_t now) {
  const bool pressed = digitalRead(kButtonPin) == LOW;
  if (pressed != lastRawPressed) {
    lastRawPressed = pressed;
    rawChangedAt = now;
  }
  if (pressed == stablePressed || now - rawChangedAt < kDebounceMs) {
    return false;
  }
  stablePressed = pressed;
  return true;
}
}  // namespace

#endif

#if defined(WAKEUPSIR_BUTTON_TEST)

namespace {
uint32_t lastReportAt;
unsigned presses;
unsigned releases;

void reportButton(const char *event) {
  printf("[Button] %s GPIO14=%s presses=%u releases=%u uptime=%lu ms\n", event,
         stablePressed ? "LOW" : "HIGH", presses, releases,
         static_cast<unsigned long>(millis()));
  fflush(stdout);
}
}  // namespace

void setup() {
  startButton();
  lastReportAt = millis();
  reportButton("READY");
}

void loop() {
  const uint32_t now = millis();
  if (updateButton(now)) {
    if (stablePressed) {
      ++presses;
    } else {
      ++releases;
    }
    reportButton(stablePressed ? "PRESS" : "RELEASE");
    lastReportAt = now;
  }
  if (now - lastReportAt >= 2000) {
    reportButton("STATE");
    lastReportAt = now;
  }
  delay(2);
}

#elif defined(WAKEUPSIR_LCD_TEST)

#include <Wire.h>

namespace {
constexpr uint8_t kRs = 1U << 0;
constexpr uint8_t kEnable = 1U << 2;
constexpr uint8_t kBacklight = 1U << 3;
constexpr const char *kTestPages[][2] = {
    {"Alarm 07:00", "Snooze 05 min"},
    {"WakeupSir", "Good morning!"},
};
uint8_t lcdAddress;
bool lcdReady;
size_t pageIndex;

bool lcdNibble(uint8_t value, uint8_t mode) {
  // Common PCF8574 backpack wiring, P0=RS, P1=RW, P2=EN, P3=backlight.
  const uint8_t pins = (value << 4) | mode | kBacklight;
  Wire.beginTransmission(lcdAddress);
  Wire.write(pins);
  Wire.write(pins | kEnable);
  Wire.write(pins);
  return Wire.endTransmission() == 0;
}

bool lcdByte(uint8_t value, uint8_t mode = 0) {
  return lcdNibble(value >> 4, mode) && lcdNibble(value & 0x0f, mode);
}

bool lcdLine(uint8_t cursor, const char *text) {
  if (!lcdByte(cursor)) {
    return false;
  }
  for (size_t column = 0; column < 16; ++column) {
    const char character = *text ? *text++ : ' ';
    if (!lcdByte(character, kRs)) {
      return false;
    }
  }
  return true;
}

bool initLcd() {
  delay(50);
  if (!lcdNibble(3, 0)) return false;
  delay(5);
  if (!lcdNibble(3, 0)) return false;
  delay(1);
  if (!lcdNibble(3, 0) || !lcdNibble(2, 0) || !lcdByte(0x28) ||
      !lcdByte(0x08) || !lcdByte(0x01)) {
    return false;
  }
  delay(2);
  return lcdByte(0x06) && lcdByte(0x0c);
}

bool showTestPage() {
  const auto &page = kTestPages[pageIndex];
  if (!lcdLine(0x80, page[0]) || !lcdLine(0xc0, page[1])) {
    puts("[LCD] FAIL: display write did not ACK");
    fflush(stdout);
    return false;
  }
  printf("[LCD] Write OK: '%s' / '%s'\n", page[0], page[1]);
  fflush(stdout);
  pageIndex = (pageIndex + 1) % (sizeof(kTestPages) / sizeof(kTestPages[0]));
  return true;
}
}  // namespace

void setup() {
  puts("[LCD] Scanning GPIO21 SDA / GPIO47 SCL at 100 kHz");
  if (!Wire.begin(21, 47, 100000)) {
    puts("[LCD] FAIL: I2C setup failed");
    fflush(stdout);
    return;
  }
  Wire.setTimeOut(20);
  unsigned candidates = 0;
  for (uint8_t address = 0x08; address <= 0x77; ++address) {
    Wire.beginTransmission(address);
    const uint8_t status = Wire.endTransmission();
    if (status == 2 || status == 3) {
      continue;
    }
    if (status != 0) {
      printf("[LCD] FAIL: I2C bus error %u at 0x%02x\n", status, address);
      fflush(stdout);
      return;
    }
    printf("[LCD] I2C ACK at 0x%02x\n", address);
    if (address >= 0x20 && address <= 0x27) {
      lcdAddress = address;
      ++candidates;
    }
  }
  if (candidates != 1) {
    printf("[LCD] Skipping text: expected one PCF8574T address, found %u\n", candidates);
  } else {
    lcdReady = initLcd();
    if (lcdReady) {
      lcdReady = showTestPage();
    } else {
      puts("[LCD] FAIL: display initialization did not ACK");
    }
  }
  fflush(stdout);
}

void loop() {
  delay(3000);
  if (lcdReady) {
    lcdReady = showTestPage();
  }
}

#elif defined(WAKEUPSIR_SPEAKER_TEST)

#include <ESP_I2S.h>

namespace {
constexpr uint32_t kSampleRate = 16000;
// One 1 kHz sine period, about 4% of 16-bit full scale.
constexpr int16_t kSine[] = {0, 490, 905, 1183, 1280, 1183, 905, 490,
                            0, -490, -905, -1183, -1280, -1183, -905, -490};
I2SClass i2s;
bool audioReady;
unsigned bursts;
unsigned automaticTones;
uint32_t nextToneAt;

bool playTone() {
  int16_t samples[128 * 2];
  for (size_t i = 0; i < 128; ++i) {
    const int16_t sample = kSine[i % (sizeof(kSine) / sizeof(kSine[0]))];
    samples[i * 2] = samples[i * 2 + 1] = sample;
  }
  for (unsigned block = 0; block < 40; ++block) {
    if (i2s.write(reinterpret_cast<const uint8_t *>(samples), sizeof(samples)) != sizeof(samples)) {
      return false;
    }
  }
  memset(samples, 0, sizeof(samples));
  return i2s.write(reinterpret_cast<const uint8_t *>(samples), sizeof(samples)) == sizeof(samples);
}
}  // namespace

void setup() {
  startButton();
  i2s.setPins(42, 41, 1);
  audioReady = i2s.begin(I2S_MODE_STD, kSampleRate, I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_STEREO);
  nextToneAt = millis();
  puts(audioReady ? "[I2S] READY BCLK=42 LRC=41 DIN=1; three automatic tones, GPIO14 repeats"
                  : "[I2S] FAIL: I2S setup failed");
  fflush(stdout);
}

void loop() {
  const uint32_t now = millis();
  const bool pressed = updateButton(now) && stablePressed;
  const bool scheduled = automaticTones < 3 && now - nextToneAt >= 2500;
  if (audioReady && (pressed || scheduled)) {
    if (scheduled) {
      nextToneAt = now;
      ++automaticTones;
    }
    const bool written = playTone();
    printf("[I2S] Tone %u %s\n", ++bursts, written ? "transmitted" : "failed to transmit");
    fflush(stdout);
  }
  delay(2);
}

#endif
