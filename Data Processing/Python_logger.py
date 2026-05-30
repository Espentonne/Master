import serial
import csv
import glob

PORT = "/dev/cu.usbserial-024FBE9B"
BAUD = 115200

existing = glob.glob("pipe_data_*.csv")
indices  = []
for f in existing:
    try:
        idx = int(f.replace("pipe_data_", "").replace(".csv", ""))
        indices.append(idx)
    except ValueError:
        pass
next_idx = max(indices) + 1 if indices else 1
filename = f"pipe_data_{next_idx:03d}.csv"

H_HEADER = ["type", "timestamp_ms",
            "hall1", "hall2", "hall3",
            "gyro_x", "gyro_y", "gyro_z",
            "accel_x", "accel_y", "accel_z",
            "mag_x", "mag_y", "mag_z",
            "grav_x", "grav_y", "grav_z"]

E_HEADER = ["type", "timestamp_ms", "enc_ticks"]

# Use a unified header — E rows leave IMU/hall columns empty
HEADER = ["type", "timestamp_ms", "enc_ticks",
          "hall1", "hall2", "hall3",
          "gyro_x", "gyro_y", "gyro_z",
          "accel_x", "accel_y", "accel_z",
          "mag_x", "mag_y", "mag_z",
          "grav_x", "grav_y", "grav_z"]

print(f"Logging to {filename} — Ctrl-C to stop")

with open(filename, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(HEADER)
    try:
        with serial.Serial(PORT, BAUD, timeout=1) as ser:
            while True:
                line = ser.readline().decode("utf-8", errors="ignore").strip()

                if line.startswith("E,"):
                    parts = line[2:].split(",")
                    if len(parts) == 2:
                        # type, timestamp, enc_ticks, then empty IMU/hall columns
                        row = ["E"] + parts + [""] * 13
                        writer.writerow(row)
                        f.flush()
                        print(row)

                elif line.startswith("H,"):
                    parts = line[2:].split(",")
                    # timestamp + H prefix fields: ts, h1,h2,h3, 9 imu, 3 grav = 16
                    if len(parts) == 16:
                        ts        = parts[0]
                        h_fields  = parts[1:]  # h1,h2,h3,gx,gy,gz,ax,ay,az,mx,my,mz,grx,gry,grz
                        # enc_ticks empty for H rows
                        row = ["H", ts, ""] + h_fields
                        writer.writerow(row)
                        f.flush()
                        print(row)

    except serial.SerialException as e:
        print(f"Serial connection lost: {e}")
    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
        print(f"Saved to {filename}")