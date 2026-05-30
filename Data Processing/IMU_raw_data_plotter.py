"""
imu_plotter_025.py
==================
Plots all IMU channels from pipe_data_025.csv against distance along the pipe,
with expected bend regions shaded.

Data file : pipe_data_025.csv  (hardcoded)
Calibration: TICKS_PER_CM = 8790 / 748  (corrected from diagram ground truth)

Expected bends (from reference diagram, Figure 29):
    304, 383, 607, 614, 636, 648, 702 cm

Channels plotted (4 subplots):
    1. Gyroscope     — gyro_x, gyro_y, gyro_z          (rad/s)
    2. Accelerometer — accel_x, accel_y, accel_z        (m/s²)
    3. Magnetometer  — mag_x, mag_y, mag_z              (µT)
    4. Gravity       — grav_x, grav_y, grav_z           (m/s²)

Dependencies
------------
    pip install pandas numpy plotly
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── hardcoded settings ────────────────────────────────────────────────────────

CSV_PATH     = "/Users/espen/Documents/Master/Python/pipe_data_025.csv"
TICKS_PER_CM = 8790 / 748      # corrected calibration

# Expected bend positions (cm) and a ±half-width shading region around each
BEND_POSITIONS_CM  = [304, 383, 607, 614, 636, 648, 702]
BEND_HALF_WIDTH_CM = 12         # shade ±12 cm around each bend

# ── load data ─────────────────────────────────────────────────────────────────

raw = pd.read_csv(CSV_PATH)

enc = (raw[raw["type"] == "E"]
       .sort_values("timestamp_ms")
       .dropna(subset=["enc_ticks"])
       .reset_index(drop=True))

imu = (raw[raw["type"] == "H"]
       .sort_values("timestamp_ms")
       .reset_index(drop=True))
imu = imu[imu["grav_x"] != 0].reset_index(drop=True)   # drop zeroed startup rows

# Map each IMU timestamp to a distance along the pipe via encoder interpolation
tick0    = enc["enc_ticks"].iloc[0]
enc["dist_cm"] = (enc["enc_ticks"] - tick0) / TICKS_PER_CM
imu_dist = np.interp(
    imu["timestamp_ms"].values,
    enc["timestamp_ms"].values,
    enc["dist_cm"].values,
)

total_cm = enc["dist_cm"].iloc[-1]

print(f"Loaded {len(imu)} IMU samples over {total_cm:.0f} cm")
print(f"Encoder calibration: {TICKS_PER_CM:.4f} ticks/cm")
print(f"Expected bends at: {BEND_POSITIONS_CM} cm")

# ── subplot layout ────────────────────────────────────────────────────────────

SUBPLOT_TITLES = (
    "Gyroscope  (rad/s)",
    "Accelerometer  (m/s²)",
    "Magnetometer  (µT)",
    "Gravity vector  (m/s²)",
)

CHANNEL_GROUPS = [
    [
        dict(col="gyro_x",  label="gyro_x",  color="#ef4444"),
        dict(col="gyro_y",  label="gyro_y",  color="#3b82f6"),
        dict(col="gyro_z",  label="gyro_z",  color="#22c55e"),
    ],
    [
        dict(col="accel_x", label="accel_x", color="#ef4444"),
        dict(col="accel_y", label="accel_y", color="#3b82f6"),
        dict(col="accel_z", label="accel_z", color="#22c55e"),
    ],
    [
        dict(col="mag_x",   label="mag_x",   color="#ef4444"),
        dict(col="mag_y",   label="mag_y",   color="#3b82f6"),
        dict(col="mag_z",   label="mag_z",   color="#22c55e"),
    ],
    [
        dict(col="grav_x",  label="grav_x",  color="#ef4444"),
        dict(col="grav_y",  label="grav_y",  color="#3b82f6"),
        dict(col="grav_z",  label="grav_z",  color="#22c55e"),
    ],
]

YUNITS = ["rad/s", "m/s²", "µT", "m/s²"]

# ── build figure ──────────────────────────────────────────────────────────────

fig = make_subplots(
    rows=4, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.055,
    subplot_titles=SUBPLOT_TITLES,
)

# ── add sensor traces ─────────────────────────────────────────────────────────

for row, group in enumerate(CHANNEL_GROUPS, start=1):
    for ch in group:
        vals = imu[ch["col"]].values
        fig.add_trace(
            go.Scatter(
                x=imu_dist,
                y=vals,
                mode="lines",
                name=ch["label"],
                line=dict(color=ch["color"], width=1.0),
                legendgroup=ch["label"],
                showlegend=(row == 1),   # show each axis label once
                hovertemplate=(
                    f"<b>{ch['label']}</b><br>"
                    "dist = %{x:.1f} cm<br>"
                    "value = %{y:.4f}<extra></extra>"
                ),
            ),
            row=row, col=1,
        )

# ── add bend region shading ───────────────────────────────────────────────────
# Merge overlapping bend windows so adjacent bends (e.g. 607, 614) form one region

def merge_windows(positions, half_width):
    windows = [(d - half_width, d + half_width) for d in positions]
    merged  = [windows[0]]
    for lo, hi in windows[1:]:
        if lo <= merged[-1][1]:          # overlaps previous → extend
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged

bend_windows = merge_windows(BEND_POSITIONS_CM, BEND_HALF_WIDTH_CM)

# Add shading to every subplot row; first window also gets a legend entry
for row in range(1, 5):
    for wi, (lo, hi) in enumerate(bend_windows):
        # Clamp to actual distance range
        lo = max(lo, 0)
        hi = min(hi, total_cm)

        showlegend_rect = (row == 1 and wi == 0)

        fig.add_vrect(
            x0=lo, x1=hi,
            fillcolor="rgba(249, 115, 22, 0.15)",
            line=dict(color="rgba(249, 115, 22, 0.55)", width=1.2),
            annotation_text=f"Bends<br>{lo:.0f}–{hi:.0f} cm" if row == 1 else "",
            annotation_position="top left",
            annotation_font=dict(size=9, color="#c05300"),
            row=row, col=1,
        )

# Invisible trace so "Expected bend region" appears in the legend
fig.add_trace(
    go.Scatter(
        x=[None], y=[None],
        mode="lines",
        name="Expected bend region",
        line=dict(color="rgba(249,115,22,0.7)", width=8),
        showlegend=True,
    ),
    row=1, col=1,
)

# ── axis labels ───────────────────────────────────────────────────────────────

for row, unit in enumerate(YUNITS, start=1):
    fig.update_yaxes(title_text=unit, row=row, col=1,
                     title_font=dict(size=11),
                     tickfont=dict(size=10),
                     gridcolor="rgba(0,0,0,0.06)",
                     zerolinecolor="rgba(0,0,0,0.15)")

fig.update_xaxes(
    title_text="Distance along pipe (cm)",
    row=4, col=1,
    title_font=dict(size=11),
    tickfont=dict(size=10),
    gridcolor="rgba(0,0,0,0.06)",
    range=[0, total_cm],
)

# ── layout ────────────────────────────────────────────────────────────────────

fig.update_layout(
    title=dict(
        text=(
            "IMU data — pipe_data_025  ·  all channels vs distance<br>"
            "<sup>"
            f"Calibration: {TICKS_PER_CM:.4f} ticks/cm  ·  "
            f"Total run: {total_cm:.0f} cm  ·  "
            f"{len(imu)} IMU samples  ·  "
            "Orange shading = expected bend region (±12 cm)"
            "</sup>"
        ),
        font=dict(size=14),
        x=0.5,
        xanchor="center",
    ),
    height=1050,
    width=1200,
    hovermode="x unified",
    legend=dict(
        font=dict(size=11),
        borderwidth=1,
        bordercolor="rgba(0,0,0,0.15)",
        x=1.01,
        y=1.0,
        tracegroupgap=8,
    ),
    margin=dict(l=70, r=160, t=100, b=60),
    plot_bgcolor="white",
    paper_bgcolor="white",
)

# ── save and show ─────────────────────────────────────────────────────────────

out_png = "imu_all_channels_025.png"
try:
    fig.write_image(out_png, scale=2)
    print(f"\nStatic image saved → {out_png}")
except Exception as e:
    print(f"\nCould not save PNG ({e})")

fig.show()
print("Interactive figure opened in browser.")