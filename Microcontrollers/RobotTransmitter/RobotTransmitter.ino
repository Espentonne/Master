#include <esp_now.h>
#include <WiFi.h>

const int POT = 35;
const int SWITCH_PIN = 33;

uint8_t receiverMAC[] = {0x24,0x6F,0x28,0xAA,0xBB,0xCC};

typedef struct struct_message {
  int potValue;
  bool direction;
} struct_message;

struct_message data;

esp_now_peer_info_t peerInfo;

void setup() {

  Serial.begin(115200);

  pinMode(POT, INPUT);
  pinMode(SWITCH_PIN, INPUT_PULLUP);

  WiFi.mode(WIFI_STA);

  if (esp_now_init() != ESP_OK) {
    Serial.println("ESP-NOW init failed");
    return;
  }

  memcpy(peerInfo.peer_addr, receiverMAC, 6);
  peerInfo.channel = 0;
  peerInfo.encrypt = false;

  esp_now_add_peer(&peerInfo);
}

void loop() {

  data.potValue = analogRead(POT);
  data.direction = digitalRead(SWITCH_PIN);

  esp_now_send(receiverMAC, (uint8_t *) &data, sizeof(data));

  Serial.print("Pot: ");
  Serial.print(data.potValue);
  Serial.print(" Dir: ");
  Serial.println(data.direction);

  delay(50);
}