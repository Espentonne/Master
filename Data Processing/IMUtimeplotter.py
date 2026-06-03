"""
imu_plot_trimmed.py
===================
Plots IMU data from a CodeCell C3 CSV with configurable start/end cutoffs.

Edit the CONFIG section below, then run:
    python3 imu_plot_trimmed.py

Dependencies:
    pip install pandas numpy plotly kaleido
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── CONFIG ────────────────────────────────────────────────────────────────────

CSV_PATH   = "/Users/espen/Documents/Master/GitHub/IMUCourse3_3.csv"

# Trim the dataset by time (seconds from start of recording).
# Set START_S = 0 and END_S = None to use the full dataset.
START_S    = 2.3     # discard everything before this time (s)
END_S      = None    # discard everything after this time (s)  — None = keep to end

# ── LOAD ──────────────────────────────────────────────────────────────────────

raw = pd.read_csv(CSV_PATH, comment="#")
raw.columns = [c.strip().lower() for c in raw.columns]
raw = raw.dropna(subset=["roll", "pitch", "yaw"]).reset_index(drop=True)

if "timestamp_ms" in raw.columns:
    raw["time_s"] = (raw["timestamp_ms"] - raw["timestamp_ms"].iloc[0]) / 1000.0
else:
    raw["time_s"] = np.arange(len(raw)) / 100.0

full_duration = raw["time_s"].iloc[-1]

# Apply cutoffs
df = raw[raw["time_s"] >= START_S].copy()
if END_S is not None:
    df = df[df["time_s"] <= END_S].copy()
df = df.reset_index(drop=True)

# Re-zero time so the plot starts at 0
df["time_s"] = df["time_s"] - df["time_s"].iloc[0]
total_s = df["time_s"].iloc[-1]

print(f"Full dataset : {len(raw)} samples, {full_duration:.2f} s")
print(f"After trim   : {len(df)} samples, {total_s:.2f} s  "
      f"(start={START_S} s, end={END_S if END_S is not None else full_duration:.2f} s)")

# ── SUBPLOT DEFINITIONS ───────────────────────────────────────────────────────

ALL_GROUPS = [
    ("Orientation  (°)", "°", [
        dict(col="roll",  label="roll",  color="#ef4444"),
        dict(col="pitch", label="pitch", color="#3b82f6"),
        dict(col="yaw",   label="yaw",   color="#22c55e"),
    ]),
    ("Accelerometer  (m/s²)", "m/s²", [
        dict(col="ax", label="accel_x", color="#ef4444"),
        dict(col="ay", label="accel_y", color="#3b82f6"),
        dict(col="az", label="accel_z", color="#22c55e"),
    ]),
    ("Gyroscope  (rad/s)", "rad/s", [
        dict(col="gx", label="gyro_x", color="#ef4444"),
        dict(col="gy", label="gyro_y", color="#3b82f6"),
        dict(col="gz", label="gyro_z", color="#22c55e"),
    ]),
]

active_groups = [g for g in ALL_GROUPS if any(ch["col"] in df.columns for ch in g[2])]
n_rows = len(active_groups)

# ── BUILD FIGURE ──────────────────────────────────────────────────────────────

fig = make_subplots(
    rows=n_rows, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.055,
    subplot_titles=[g[0] for g in active_groups],
)

for row, (title, unit, channels) in enumerate(active_groups, start=1):
    for ch in channels:
        if ch["col"] not in df.columns:
            continue
        fig.add_trace(
            go.Scatter(
                x=df["time_s"],
                y=df[ch["col"]].values,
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
            row=row, col=1,
        )

# ── AXIS LABELS ───────────────────────────────────────────────────────────────

for row, (title, unit, _) in enumerate(active_groups, start=1):
    fig.update_yaxes(
        title_text=unit, row=row, col=1,
        title_font=dict(size=11), tickfont=dict(size=10),
        gridcolor="rgba(0,0,0,0.06)", zerolinecolor="rgba(0,0,0,0.15)",
    )

fig.update_xaxes(
    title_text="Time (s)", row=n_rows, col=1,
    title_font=dict(size=11), tickfont=dict(size=10),
    gridcolor="rgba(0,0,0,0.06)", range=[0, total_s],
)

# ── LAYOUT ────────────────────────────────────────────────────────────────────

trim_note = f"start cut: {START_S} s  ·  end cut: {END_S if END_S is not None else '—'} s"
cols_found = [ch["col"] for g in active_groups for ch in g[2] if ch["col"] in df.columns]

fig.update_layout(
    title=dict(
        text=(
            f"IMU data  ·  {CSV_PATH.split('/')[-1]}<br>"
            f"<sup>{len(df)} samples  ·  {total_s:.2f} s  ·  {trim_note}  ·  "
            f"channels: {', '.join(cols_found)}</sup>"
        ),
        font=dict(size=14), x=0.5, xanchor="center",
    ),
    height=300 * n_rows + 150,
    width=1200,
    hovermode="x unified",
    legend=dict(
        font=dict(size=11), borderwidth=1,
        bordercolor="rgba(0,0,0,0.15)",
        x=1.01, y=1.0, tracegroupgap=8,
    ),
    margin=dict(l=70, r=160, t=100, b=60),
    plot_bgcolor="white",
    paper_bgcolor="white",
)

# ── SAVE & SHOW ───────────────────────────────────────────────────────────────

stem = CSV_PATH.rsplit(".", 1)[0]
out_html = stem + "_plot.html"
out_png  = stem + "_plot.png"

fig.write_html(out_html)
print(f"Interactive plot saved → {out_html}")

try:
    fig.write_image(out_png, scale=2)
    print(f"Static PNG saved      → {out_png}")
except Exception as e:
    print(f"PNG export skipped    ({e})")

fig.show()