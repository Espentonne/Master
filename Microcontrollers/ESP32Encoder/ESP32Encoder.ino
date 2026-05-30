#include <Arduino.h>

#define LINK_RX_PIN  4
#define LINK_TX_PIN  5
#define ENC_A_PIN   18
#define ENC_B_PIN   19

HardwareSerial LinkSerial(1);
volatile long enc_ticks = 0;
volatile unsigned long enc_time_ms = 0;

static long   last_ticks = 0;
static String buf;

void IRAM_ATTR encoderISR() {
    if (digitalRead(ENC_B_PIN) == HIGH) {
        enc_ticks++;
    } else {
        enc_ticks--;
    }
    enc_time_ms = millis();
}

void setup() {
    Serial.begin(115200);
    LinkSerial.begin(9600, SERIAL_8N1, LINK_RX_PIN, LINK_TX_PIN);
    pinMode(ENC_A_PIN, INPUT_PULLUP);
    pinMode(ENC_B_PIN, INPUT_PULLUP);
    attachInterrupt(digitalPinToInterrupt(ENC_A_PIN), encoderISR, RISING);
}

void loop() {
    // Print encoder row on every new tick
    long ticks = enc_ticks;
    if (ticks != last_ticks) {
        last_ticks = ticks;
        Serial.printf("E,%lu,%ld\n", enc_time_ms, ticks);
    }

    // Print every C3 packet as its own row with current timestamp
    while (LinkSerial.available()) {
        char c = LinkSerial.read();
        if (c == '\n') {
            if (buf.length() > 0) {
                Serial.printf("H,%lu,%s\n", millis(), buf.c_str());
            }
            buf = "";
        } else {
            buf += c;
        }
    }
}