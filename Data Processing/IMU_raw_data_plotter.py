"""
imu_plotter_time.py
===================
Plots all IMU channels from a CodeCell C3 CSV against time.

Usage:
    python3 imu_plotter_time.py imu_data_20240603_120000.csv

Channels plotted (4 subplots):
    1. Orientation  — roll, pitch, yaw          (°)
    2. Accelerometer — ax, ay, az               (m/s²)
    3. Gyroscope    — gx, gy, gz                (rad/s)
    4. [auto-hidden if columns absent]

Dependencies
------------
    pip install pandas numpy plotly kaleido
"""

import sys
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── config ────────────────────────────────────────────────────────────────────

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "imu_data.csv"

# ── load & normalise ──────────────────────────────────────────────────────────

raw = pd.read_csv(CSV_PATH, comment="#")
raw.columns = [c.strip().lower() for c in raw.columns]

# Build a time_s column from whatever timestamp column exists
if "timestamp_ms" in raw.columns:
    raw["time_s"] = (raw["timestamp_ms"] - raw["timestamp_ms"].iloc[0]) / 1000.0
elif "time_s" in raw.columns:
    raw["time_s"] = raw["time_s"] - raw["time_s"].iloc[0]
else:
    raw["time_s"] = np.arange(len(raw)) / 100.0   # assume 100 Hz fallback

total_s = raw["time_s"].iloc[-1]
print(f"Loaded {len(raw)} samples over {total_s:.2f} s  ({CSV_PATH})")

# ── subplot definitions ───────────────────────────────────────────────────────
# Each entry: (title, y-unit, list of channel dicts)
# Channels that are absent from the CSV are silently skipped.

ALL_GROUPS = [
    (
        "Orientation  (°)",
        "°",
        [
            dict(col="roll",  label="roll",  color="#ef4444"),
            dict(col="pitch", label="pitch", color="#3b82f6"),
            dict(col="yaw",   label="yaw",   color="#22c55e"),
        ],
    ),
    (
        "Accelerometer  (m/s²)",
        "m/s²",
        [
            dict(col="ax", label="accel_x", color="#ef4444"),
            dict(col="ay", label="accel_y", color="#3b82f6"),
            dict(col="az", label="accel_z", color="#22c55e"),
        ],
    ),
    (
        "Gyroscope  (rad/s)",
        "rad/s",
        [
            dict(col="gx", label="gyro_x", color="#ef4444"),
            dict(col="gy", label="gyro_y", color="#3b82f6"),
            dict(col="gz", label="gyro_z", color="#22c55e"),
        ],
    ),
]

# Keep only groups where at least one column exists in the CSV
active_groups = [
    g for g in ALL_GROUPS
    if any(ch["col"] in raw.columns for ch in g[2])
]

if not active_groups:
    print("No recognised IMU columns found. Expected: roll/pitch/yaw, ax/ay/az, gx/gy/gz")
    sys.exit(1)

n_rows = len(active_groups)

# ── build figure ──────────────────────────────────────────────────────────────

fig = make_subplots(
    rows=n_rows,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.055,
    subplot_titles=[g[0] for g in active_groups],
)

# ── traces ────────────────────────────────────────────────────────────────────

for row, (title, unit, channels) in enumerate(active_groups, start=1):
    for ch in channels:
        if ch["col"] not in raw.columns:
            continue
        vals = raw[ch["col"]].values
        fig.add_trace(
            go.Scatter(
                x=raw["time_s"],
                y=vals,
                mode="lines",
                name=ch["label"],
                line=dict(color=ch["color"], width=1.0),
                legendgroup=ch["label"],
                showlegend=(row == 1),
                hovertemplate=(
                    f"<b>{ch['label']}</b><br>"
                    "time = %{x:.3f} s<br>"
                    "value = %{y:.4f}<extra></extra>"
                ),
            ),
            row=row,
            col=1,
        )

# ── axis labels ───────────────────────────────────────────────────────────────

for row, (title, unit, _) in enumerate(active_groups, start=1):
    fig.update_yaxes(
        title_text=unit,
        row=row, col=1,
        title_font=dict(size=11),
        tickfont=dict(size=10),
        gridcolor="rgba(0,0,0,0.06)",
        zerolinecolor="rgba(0,0,0,0.15)",
    )

fig.update_xaxes(
    title_text="Time (s)",
    row=n_rows, col=1,
    title_font=dict(size=11),
    tickfont=dict(size=10),
    gridcolor="rgba(0,0,0,0.06)",
    range=[0, total_s],
)

# ── layout ────────────────────────────────────────────────────────────────────

cols_found = [ch["col"] for g in active_groups for ch in g[2] if ch["col"] in raw.columns]

fig.update_layout(
    title=dict(
        text=(
            f"IMU data  ·  {CSV_PATH.split('/')[-1]}<br>"
            "<sup>"
            f"Total duration: {total_s:.2f} s  ·  "
            f"{len(raw)} samples  ·  "
            f"Channels: {', '.join(cols_found)}"
            "</sup>"
        ),
        font=dict(size=14),
        x=0.5,
        xanchor="center",
    ),
    height=300 * n_rows + 150,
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

# ── save & show ───────────────────────────────────────────────────────────────

stem = CSV_PATH.rsplit(".", 1)[0]
out_png = stem + "_plot.png"

try:
    fig.write_image(out_png, scale=2)
    print(f"Static image saved → {out_png}")
except Exception as e:
    print(f"Could not save PNG ({e})  — install kaleido: pip install kaleido")

fig.show()
print("Interactive figure opened in browser.")