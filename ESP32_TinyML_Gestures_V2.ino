#include <ESP32-Ultrasonic-Gestures_v2_inferencing.h>

#include <Wire.h>
#include <LiquidCrystal_I2C.h>
#include <cstdio>
#include <cstring>

// ---------- Hardware Configuration ----------
constexpr uint8_t LCD_ADDRESS        = 0x27;
constexpr uint8_t LCD_COLUMNS        = 16;
constexpr uint8_t LCD_ROWS           = 2;

constexpr uint8_t TRIG_PIN           = 2;
constexpr uint8_t ECHO_PIN           = 27;
constexpr uint8_t BUZZER_PIN         = 25;

// ---------- Sampling & Inference Timing ----------
constexpr long          HARD_DANGER_CM           = 10;     // Deterministic safety interlock
constexpr long          MAX_RANGE_CM             = 200;    // Must match training clamp
constexpr unsigned long SAMPLE_INT_MS            = 40;     // 25 Hz (matches training)
constexpr unsigned long INFER_INT_MS             = 250;    // 250 ms stride (matches training)
constexpr float         CONFIDENCE_THRESH        = 0.65f;

constexpr float         SPEED_OF_SOUND_CM_PER_US = 0.0343f;
constexpr unsigned long ECHO_TIMEOUT_US          = 15000UL;

constexpr float         SWIPE_CONF_THRESH        = 0.55f;
constexpr float         APPROACH_CONF_THRESH     = 0.75f;
constexpr long          APPROACH_MAX_CM          = 60;     // Ignore ML approach alarms beyond 60 cm
constexpr float         MIN_CLOSING_DELTA_CM     = 15.0f;  // Must actually move closer across window
constexpr uint8_t       APPROACH_HITS_REQ        = 2;      // 2 consecutive windows (500 ms)
constexpr uint8_t       SWIPE_HITS_REQ           = 2;      // 2 consecutive windows (500 ms)

// ---------- Globals ----------
LiquidCrystal_I2C lcd(LCD_ADDRESS, LCD_COLUMNS, LCD_ROWS);

float  sampleBuffer[EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE];
float  inferBuffer[EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE];
size_t samplesCollected = 0;

unsigned long prevSampleMillis = 0;
unsigned long prevInferMillis  = 0;
unsigned long prevBuzzerMillis = 0;
bool          buzzerState      = LOW;
long          latestDistCm     = MAX_RANGE_CM;

const char* currentLabel   = "CALIBRATING";
float       currentConf    = 0.0f;
uint8_t     approachStreak = 0;
uint8_t     swipeStreak    = 0;

long    rawRing[3] = { MAX_RANGE_CM, MAX_RANGE_CM, MAX_RANGE_CM };
uint8_t rawRingIdx = 0;

// ---------- Helpers ----------
long readDistanceCm() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);

  const unsigned long duration = pulseIn(ECHO_PIN, HIGH, ECHO_TIMEOUT_US);
  if (duration == 0) return MAX_RANGE_CM;

  long cm = static_cast<long>(duration * SPEED_OF_SOUND_CM_PER_US / 2.0f);
  return (cm > MAX_RANGE_CM) ? MAX_RANGE_CM : cm;
}

long median3(long a, long b, long c) {
  if ((a >= b && a <= c) || (a >= c && a <= b)) return a;
  if ((b >= a && b <= c) || (b >= c && b <= a)) return b;
  return c;
}

long readFilteredDistanceCm() {
  rawRing[rawRingIdx] = readDistanceCm();
  rawRingIdx = (rawRingIdx + 1) % 3;
  return median3(rawRing[0], rawRing[1], rawRing[2]);
}

void pushSample(float val) {
  memmove(sampleBuffer, sampleBuffer + 1,
          (EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE - 1) * sizeof(float));
  sampleBuffer[EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE - 1] = val;

  if (samplesCollected < EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE) {
    samplesCollected++;
  }
}

void printPaddedLine(uint8_t row, const char* text) {
  char buf[LCD_COLUMNS + 1];
  size_t len = strnlen(text, LCD_COLUMNS);
  memcpy(buf, text, len);
  for (size_t i = len; i < LCD_COLUMNS; ++i) buf[i] = ' ';
  buf[LCD_COLUMNS] = '\0';

  lcd.setCursor(0, row);
  lcd.print(buf);
}

void runTinyMLInference() {
  memcpy(inferBuffer, sampleBuffer, sizeof(sampleBuffer));

  float minCm = inferBuffer[0];
  float maxCm = inferBuffer[0];
  float firstHalfSum = 0.0f;
  float secondHalfSum = 0.0f;
  const size_t half = EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE / 2;

  for (size_t i = 0; i < EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE; i++) {
    if (inferBuffer[i] < minCm) minCm = inferBuffer[i];
    if (inferBuffer[i] > maxCm) maxCm = inferBuffer[i];
    if (i < half) firstHalfSum += inferBuffer[i];
    else          secondHalfSum += inferBuffer[i];
  }

  const float firstHalfAvg  = firstHalfSum / half;
  const float secondHalfAvg = secondHalfSum / (EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE - half);
  const float avgCm         = (firstHalfSum + secondHalfSum) / EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE;
  const bool  isClosingIn   = (firstHalfAvg - secondHalfAvg) >= MIN_CLOSING_DELTA_CM;

  signal_t signal;
  int err = numpy::signal_from_buffer(inferBuffer, EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE, &signal);
  if (err != 0) {
    Serial.printf("Signal error: %d\n", err);
    return;
  }

  ei_impulse_result_t result = { 0 };
  EI_IMPULSE_ERROR res = run_classifier(&signal, &result, false);
  if (res != EI_IMPULSE_OK) {
    Serial.printf("Classifier error: %d\n", res);
    return;
  }

  float bestVal = 0.0f;
  size_t bestIdx = 0;
  for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
    if (result.classification[i].value > bestVal) {
      bestVal = result.classification[i].value;
      bestIdx = i;
    }
  }

  const char* rawLabel = result.classification[bestIdx].label;
  float reqThresh = CONFIDENCE_THRESH;
  if (strcmp(rawLabel, "swipe_wave") == 0)     reqThresh = SWIPE_CONF_THRESH;
  if (strcmp(rawLabel, "rapid_approach") == 0) reqThresh = APPROACH_CONF_THRESH;

  currentConf = bestVal;
  if (bestVal < reqThresh) {
    currentLabel   = "UNCERTAIN";
    approachStreak = 0;
    swipeStreak    = 0;
  } else if (strcmp(rawLabel, "rapid_approach") == 0) {
    swipeStreak = 0;
    if (isClosingIn && latestDistCm <= APPROACH_MAX_CM) {
      if (approachStreak < APPROACH_HITS_REQ) approachStreak++;
    } else {
      approachStreak = 0;
    }
    currentLabel = (approachStreak >= APPROACH_HITS_REQ) ? "rapid_approach" : "UNCERTAIN";
  } else if (strcmp(rawLabel, "swipe_wave") == 0) {
    approachStreak = 0;
    if (swipeStreak < SWIPE_HITS_REQ) swipeStreak++;
    // Hold the previous stable label on a 1-frame transient
    if (swipeStreak >= SWIPE_HITS_REQ) {
      currentLabel = "swipe_wave";
    }
  } else {
    approachStreak = 0;
    swipeStreak    = 0;
    currentLabel   = rawLabel;
  }

  Serial.printf("Win[min:%.0f max:%.0f avg:%.0f d:%.0f] | DSP:%dms NN:%dms | ",
                minCm, maxCm, avgCm, (firstHalfAvg - secondHalfAvg),
                result.timing.dsp, result.timing.classification);
  for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
    Serial.printf("%s:%.2f ", result.classification[i].label, result.classification[i].value);
  }
  Serial.printf("-> %s\n", currentLabel);
}

void updateLcd() {
  char top[LCD_COLUMNS + 1];
  snprintf(top, sizeof(top), "Dist: %3ld cm", latestDistCm);
  printPaddedLine(0, top);

  char bot[LCD_COLUMNS + 1];
  if (latestDistCm < HARD_DANGER_CM) {
    snprintf(bot, sizeof(bot), "DANGER! <10cm");
  } else if (strcmp(currentLabel, "rapid_approach") == 0) {
    snprintf(bot, sizeof(bot), "APPROACH %3d%%", (int)(currentConf * 100));
  } else if (strcmp(currentLabel, "swipe_wave") == 0) {
    snprintf(bot, sizeof(bot), "SWIPE    %3d%%", (int)(currentConf * 100));
  } else if (strcmp(currentLabel, "hover_hold") == 0) {
    snprintf(bot, sizeof(bot), "HOVER    %3d%%", (int)(currentConf * 100));
  } else if (strcmp(currentLabel, "idle") == 0) {
    snprintf(bot, sizeof(bot), "IDLE     %3d%%", (int)(currentConf * 100));
  } else {
    snprintf(bot, sizeof(bot), "%s", currentLabel);
  }
  printPaddedLine(1, bot);
}

void updateBuzzer(unsigned long now) {
  unsigned long buzzInterval = 0;
  if (latestDistCm < HARD_DANGER_CM ||
      (strcmp(currentLabel, "rapid_approach") == 0 && latestDistCm <= APPROACH_MAX_CM)) {
    buzzInterval = 120; // Urgent rapid beep
  } else if (strcmp(currentLabel, "swipe_wave") == 0) {
    buzzInterval = 400; // Gentle chirp
  }

  if (buzzInterval == 0) {
    buzzerState = LOW;
    digitalWrite(BUZZER_PIN, LOW);
  } else if (now - prevBuzzerMillis >= buzzInterval) {
    prevBuzzerMillis = now;
    buzzerState = !buzzerState;
    digitalWrite(BUZZER_PIN, buzzerState);
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW);

  lcd.init();
  lcd.backlight();
  lcd.clear();
  printPaddedLine(0, "ESP32 TinyML V2");
  printPaddedLine(1, "Filling window..");

  for (size_t i = 0; i < EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE; i++) {
    sampleBuffer[i] = static_cast<float>(MAX_RANGE_CM);
  }
}

void loop() {
  const unsigned long now = millis();

  // 1. Deterministic 25 Hz median-filtered sampling into FIFO buffer
  if (now - prevSampleMillis >= SAMPLE_INT_MS) {
    prevSampleMillis = now;
    latestDistCm = readFilteredDistanceCm();
    pushSample(static_cast<float>(latestDistCm));
  }

  // 2. Run on-device TinyML inference + LCD update every 250 ms
  if (samplesCollected >= EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE &&
      now - prevInferMillis >= INFER_INT_MS) {
    prevInferMillis = now;
    runTinyMLInference();
    updateLcd();
  }

  // 3. Keep buzzer decoupled so 120 ms urgent pulse and <10 cm interlock stay crisp
  updateBuzzer(now);
}

