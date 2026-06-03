// CodeCell_IMU_Serial.ino
// Streams IMU data (roll, pitch, yaw + accel + gyro) over USB serial
// Upload via Arduino IDE with board: ESP32C3 Dev Module

#include "CodeCell.h"

CodeCell myCodeCell;

// IMU data variables
float roll, pitch, yaw;
float ax, ay, az;   // linear acceleration (m/s²)
float gx, gy, gz;   // gyroscope (rad/s)

void setup() {
  Serial.begin(115200);
  delay(1000);
  myCodeCell.Init(MOTION_ROTATION | MOTION_ACCELEROMETER | MOTION_GYRO);
  Serial.println("# timestamp_ms,roll,pitch,yaw,ax,ay,az,gx,gy,gz");
}

void loop() {
  if (myCodeCell.Run(100)) {
    myCodeCell.Motion_RotationRead(roll, pitch, yaw);
    myCodeCell.Motion_AccelerometerRead(ax, ay, az);
    myCodeCell.Motion_GyroRead(gx, gy, gz);

    Serial.print(millis()); Serial.print(",");
    Serial.print(roll, 2);  Serial.print(",");
    Serial.print(pitch, 2); Serial.print(",");
    Serial.print(yaw, 2);   Serial.print(",");
    Serial.print(ax, 3);    Serial.print(",");
    Serial.print(ay, 3);    Serial.print(",");
    Serial.print(az, 3);    Serial.print(",");
    Serial.print(gx, 3);    Serial.print(",");
    Serial.print(gy, 3);    Serial.print(",");
    Serial.println(gz, 3);
  }
}