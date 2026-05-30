#include <Arduino.h>
#include <CodeCell.h>

#define HALL1_PIN   1
#define HALL2_PIN   2
#define HALL3_PIN   3
#define UART_TX_PIN 7
#define UART_RX_PIN 5

HardwareSerial LinkSerial(1);
CodeCell myCell;

void setup() {
    Serial.begin(115200);
    delay(500);
    myCell.Init(MOTION_GRAVITY | MOTION_GYRO | MOTION_ACCELEROMETER | MOTION_MAGNETOMETER);
    delay(200);
    LinkSerial.begin(9600, SERIAL_8N1, UART_RX_PIN, UART_TX_PIN);
}

void loop() {
    if (myCell.Run(10)) {
        float gx, gy, gz;
        float ax, ay, az;
        float mx, my, mz;
        float grx, gry, grz;

        myCell.Motion_GyroRead(gx, gy, gz);
        myCell.Motion_AccelerometerRead(ax, ay, az);
        myCell.Motion_MagnetometerRead(mx, my, mz);
        myCell.Motion_GravityRead(grx, gry, grz);

        int h1 = 0, h2 = 0, h3 = 0;
        for (int i = 0; i < 8; i++) {
            h1 += analogRead(HALL1_PIN);
            h2 += analogRead(HALL2_PIN);
            h3 += analogRead(HALL3_PIN);
            delayMicroseconds(50);
        }
        h1 >>= 3; h2 >>= 3; h3 >>= 3;

        // Packet: H,h1,h2,h3,gx,gy,gz,ax,ay,az,mx,my,mz,grx,gry,grz
        LinkSerial.printf("H,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                          h1, h2, h3,
                          gx, gy, gz,
                          ax, ay, az,
                          mx, my, mz,
                          grx, gry, grz);

        Serial.printf("H,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                      h1, h2, h3,
                      gx, gy, gz,
                      ax, ay, az,
                      mx, my, mz,
                      grx, gry, grz);
    }
}