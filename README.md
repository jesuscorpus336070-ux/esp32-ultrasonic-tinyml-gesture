# ESP32 Real-Time Ultrasonic Gesture Recognition (TinyML)

Real-time embedded C++ firmware running on an ESP32 microcontroller that classifies hand gestures (*idle, hover, swipe, rapid approach*) using an HC-SR04 ultrasonic sensor and an Edge Impulse TinyML inference SDK.

## System Pipeline
1. **Sense (HC-SR04):** Captures ultrasonic pulse timing to compute real-time distance measurements.
2. **Buffer (25 Hz Non-Blocking Loop):** Samples distance data at a deterministic 25 Hz rate using a non-blocking `millis()` timing loop and a ring-buffer array to prevent execution stalls.
3. **Infer (Edge Impulse SDK):** Feeds buffered time-series windows into the Edge Impulse DSP and `run_classifier` pipeline to output gesture probabilities within embedded RAM/latency limits.
4. **Act (I2C LCD & Buzzer):** Applies state-based threshold logic to drive real-time status updates on a 16x2 I2C LCD and trigger audible buzzer alerts.

## Tech Stack
- **Language:** C++ (Embedded Firmware)
- **Hardware:** ESP32, HC-SR04 Ultrasonic Sensor, 16x2 I2C LCD, Active Buzzer
- **ML & Tools:** Edge Impulse SDK, Arduino IDE

## Dependencies
- `LiquidCrystal_I2C` (Arduino Library Manager)
- `ESP32-Ultrasonic-Gestures_v2_inferencing.h` (Exported Edge Impulse Arduino SDK)
