#!/usr/bin/env python3
# read_imu.py — receives IMU data from CodeCell C3 over USB serial

import serial
import serial.tools.list_ports
import csv
import time
from datetime import datetime

BAUD = 115200
OUTPUT_FILE = f"imu_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

def find_codecell_port():
    """Auto-detect the CodeCell's USB serial port."""
    ports = serial.tools.list_ports.comports()
    for p in ports:
        # ESP32-C3 usually shows up as a USB CDC device
        if "usbmodem" in p.device or "usbserial" in p.device or "CP210" in (p.description or ""):
            return p.device
    return None

def main():
    port = find_codecell_port()
    if not port:
        print("CodeCell not found. Available ports:")
        for p in serial.tools.list_ports.comports():
            print(f"  {p.device}  —  {p.description}")
        port = input("Enter port manually (e.g. /dev/cu.usbmodem1101): ").strip()

    print(f"Connecting to {port} at {BAUD} baud...")
    ser = serial.Serial(port, BAUD, timeout=2)
    time.sleep(1)
    ser.reset_input_buffer()

    print(f"Logging to {OUTPUT_FILE}  (Ctrl+C to stop)\n")

    with open(OUTPUT_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp_ms", "roll", "pitch", "yaw", "ax", "ay", "az", "gx", "gy", "gz"])

        try:
            while True:
                line = ser.readline().decode("utf-8", errors="ignore").strip()
                if not line or line.startswith("#"):
                    continue

                values = line.split(",")
                print(line)         # live print to terminal
                writer.writerow(values)
                f.flush()           # write immediately so you can open the CSV mid-session

        except KeyboardInterrupt:
            print(f"\nStopped. Data saved to {OUTPUT_FILE}")
        finally:
            ser.close()

if __name__ == "__main__":
    main()