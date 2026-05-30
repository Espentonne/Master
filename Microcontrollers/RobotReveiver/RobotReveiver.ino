#include <esp_now.h>
#include <WiFi.h>
#include <ESP32Servo.h>

const int ESC_PIN1 = 1;
const int ESC_PIN2 = 2;

Servo escServo1;
Servo escServo2;

const int ESC_MIN = 1000;
const int ESC_NEUTRAL = 1500;
const int ESC_MAX = 2000;

unsigned long lastRecvTime = 0;
const unsigned long FAILSAFE_MS = 2000;

volatile int targetThrottle1 = ESC_NEUTRAL;
volatile int targetThrottle2 = ESC_NEUTRAL;

typedef struct struct_message {
  int potValue;
  bool direction;
} struct_message;

struct_message data;

void OnDataRecv(const esp_now_recv_info *info,
                const uint8_t *incomingData,
                int len) {
  memcpy(&data, incomingData, sizeof(data));
  lastRecvTime = millis();

  if (data.direction == LOW) {
    targetThrottle1 = map(data.potValue, 0, 4095, ESC_NEUTRAL, ESC_MAX);
  } else {
    targetThrottle1 = map(data.potValue, 0, 4095, ESC_NEUTRAL, ESC_MIN);
  }

  targetThrottle2 = constrain(2 * ESC_NEUTRAL - targetThrottle1, ESC_MIN, ESC_MAX);
}

void setup() {
  Serial.begin(115200);

  escServo1.attach(ESC_PIN1, ESC_MIN, ESC_MAX);
  escServo2.attach(ESC_PIN2, ESC_MIN, ESC_MAX);
  escServo1.writeMicroseconds(ESC_NEUTRAL);
  escServo2.writeMicroseconds(ESC_NEUTRAL);

  Serial.println("Arming ESCs...");
  delay(3000);
  Serial.println("ESCs Armed");

  WiFi.mode(WIFI_STA);

  if (esp_now_init() != ESP_OK) {
    Serial.println("ESP-NOW init failed");
    return;
  }

  esp_now_register_recv_cb(OnDataRecv);
  lastRecvTime = millis();

  Serial.println("Ready");
}

void loop() {
  if (millis() - lastRecvTime > FAILSAFE_MS) {
    escServo1.writeMicroseconds(ESC_NEUTRAL);
    escServo2.writeMicroseconds(ESC_NEUTRAL);
  } else {
    escServo1.writeMicroseconds(targetThrottle1);
    escServo2.writeMicroseconds(targetThrottle1);
  }
}