"""
pipe_path_plot.py
=================
Reconstructs and plots the 3-D path of a pipe-inspection robot.

Method
------
Bend detection from IMU gravity rates alone proved unreliable for this pipe
(the gravity vector rotates continuously in 3D, not just at discrete bends).

The corrected approach:
  1. Segment lengths are taken from the known pipe diagram:
        304, 79, 224, 7, 22, 12, 54, 46 cm  (total = 748 cm)
  2. The encoder tick total (8790 ticks) is used to recalibrate:
        TICKS_PER_CM = 8790 / 748 = 11.75  (not the original 3694/200 = 18.47)
  3. The IMU gravity vector is averaged over each segment to determine the
     pipe-axis direction (perpendicular to gravity) for that segment.
  4. Positions are integrated by dead-reckoning along each segment direction.

Usage
-----
    python pipe_path_plot.py                          # uses default CSV path
    python pipe_path_plot.py path/to/pipe_data.csv   # explicit path

Output
------
    Interactive Plotly 3-D figure shown in the browser.
    Static PNG  pipe_path_3d.png  saved alongside this script.

Dependencies
------------
    pip install pandas numpy scipy plotly kaleido
"""

import sys
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── configuration ─────────────────────────────────────────────────────────────

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "pipe_data_025.csv"

# Known segment lengths (cm) from the pipe diagram — order matches robot travel
SEGMENT_LENGTHS_CM = [304, 79, 224, 7, 22, 12, 54, 46]

# Total encoder ticks observed in this run
TOTAL_TICKS = 8790

# Corrected calibration: ticks per centimetre
TICKS_PER_CM = TOTAL_TICKS / sum(SEGMENT_LENGTHS_CM)   # ≈ 11.75

# IMU smoothing window (samples; ~10 cm at typical speed)
GRAV_SMOOTH = 25

# ── load data ─────────────────────────────────────────────────────────────────

raw = pd.read_csv("/Users/espen/Documents/Master/Python/pipe_data_025.csv")

enc = (raw[raw["type"] == "E"]
       .sort_values("timestamp_ms")
       .dropna(subset=["enc_ticks"])
       .reset_index(drop=True))

imu = (raw[raw["type"] == "H"]
       .sort_values("timestamp_ms")
       .reset_index(drop=True))
imu = imu[imu["grav_x"] != 0].reset_index(drop=True)   # drop zeroed startup rows

tick0 = enc["enc_ticks"].iloc[0]
enc["dist_cm"] = (enc["enc_ticks"] - tick0) / TICKS_PER_CM
total_enc_cm = enc["dist_cm"].iloc[-1]

# Map each IMU sample to a distance along the pipe (encoder domain)
imu_t    = imu["timestamp_ms"].values
imu_dist = np.interp(imu_t, enc["timestamp_ms"].values, enc["dist_cm"].values)

# Normalise gravity
gx = imu["grav_x"].values.copy()
gy = imu["grav_y"].values.copy()
gz = imu["grav_z"].values.copy()
gmag = np.sqrt(gx**2 + gy**2 + gz**2)
gmag[gmag == 0] = 1
gx /= gmag;  gy /= gmag;  gz /= gmag

# Smooth gravity to reduce vibration noise
gxs = uniform_filter1d(gx, GRAV_SMOOTH)
gys = uniform_filter1d(gy, GRAV_SMOOTH)
gzs = uniform_filter1d(gz, GRAV_SMOOTH)
gsm = np.sqrt(gxs**2 + gys**2 + gzs**2)
gsm[gsm == 0] = 1
gxs /= gsm;  gys /= gsm;  gzs /= gsm

# ── compute gravity vector per segment ────────────────────────────────────────

total_real_cm = float(sum(SEGMENT_LENGTHS_CM))

# Segment boundaries in encoder distance (scaled from real lengths)
enc_scale = total_enc_cm / total_real_cm
cum = 0.0
seg_enc_bounds = [0.0]
for length in SEGMENT_LENGTHS_CM:
    cum += length * enc_scale
    seg_enc_bounds.append(cum)


def mean_grav(lo_d, hi_d):
    """Average normalised gravity over an encoder-distance window."""
    mid  = (lo_d + hi_d) / 2
    half = max(2.0, (hi_d - lo_d) * 0.30)
    mask = (imu_dist >= mid - half) & (imu_dist <= mid + half)
    if mask.sum() < 2:
        mask = (imu_dist >= lo_d) & (imu_dist <= hi_d)
    g = np.array([gxs[mask].mean(), gys[mask].mean(), gzs[mask].mean()])
    n = np.linalg.norm(g)
    return g / n if n > 1e-6 else np.array([0.0, 0.0, -1.0])


seg_gravs = [mean_grav(seg_enc_bounds[i], seg_enc_bounds[i + 1])
             for i in range(len(SEGMENT_LENGTHS_CM))]

# ── derive pipe-axis direction per segment ────────────────────────────────────


def grav_perp(prev_dir, g):
    """Project prev_dir onto the plane perpendicular to gravity."""
    v = prev_dir - np.dot(prev_dir, g) * g
    n = np.linalg.norm(v)
    if n > 0.05:
        return v / n
    # Fallback: any perpendicular
    perp = np.cross(g, np.array([0.0, 1.0, 0.0]))
    n = np.linalg.norm(perp)
    if n < 0.05:
        perp = np.cross(g, np.array([1.0, 0.0, 0.0]))
    return perp / np.linalg.norm(perp)


# Seed: robot enters along +X direction
seed = np.array([1.0, 0.0, 0.0])
g0   = seg_gravs[0]
seed = seed - np.dot(seed, g0) * g0
seed /= np.linalg.norm(seed)

seg_dirs = [seed]
for g in seg_gravs[1:]:
    seg_dirs.append(grav_perp(seg_dirs[-1], g))

# ── dead-reckoning: integrate positions ──────────────────────────────────────

positions = [np.zeros(3)]
for length, direction in zip(SEGMENT_LENGTHS_CM, seg_dirs):
    positions.append(positions[-1] + length * direction)

# ── build dense path for plotting (interpolate within each segment) ───────────

INTERP_STEPS = 40   # points per segment

path_x, path_y, path_z, path_d = [], [], [], []
cum_d = 0.0
for i, (length, direction) in enumerate(zip(SEGMENT_LENGTHS_CM, seg_dirs)):
    p0 = positions[i]
    p1 = positions[i + 1]
    for t in np.linspace(0, 1, INTERP_STEPS + 1):
        path_x.append(float(p0[0] + t * (p1[0] - p0[0])))
        path_y.append(float(p0[1] + t * (p1[1] - p0[1])))
        path_z.append(float(p0[2] + t * (p1[2] - p0[2])))
        path_d.append(cum_d + t * length)
    cum_d += length

# ── bend positions (segment junctions) ───────────────────────────────────────

bend_x  = [float(positions[i][0]) for i in range(1, len(positions) - 1)]
bend_y  = [float(positions[i][1]) for i in range(1, len(positions) - 1)]
bend_z  = [float(positions[i][2]) for i in range(1, len(positions) - 1)]
bend_d  = [float(sum(SEGMENT_LENGTHS_CM[:i])) for i in range(1, len(SEGMENT_LENGTHS_CM))]
bend_lbl = [f"Bend @ {int(d)} cm" for d in bend_d]

# ── segment midpoint labels ───────────────────────────────────────────────────

mid_x, mid_y, mid_z, mid_lbl = [], [], [], []
for i, length in enumerate(SEGMENT_LENGTHS_CM):
    p0, p1 = positions[i], positions[i + 1]
    mid = (p0 + p1) / 2
    mid_x.append(float(mid[0]))
    mid_y.append(float(mid[1]))
    mid_z.append(float(mid[2]))
    mid_lbl.append(f"{length} cm")

# ── 100 cm tick markers ───────────────────────────────────────────────────────

tick_x, tick_y, tick_z, tick_lbl = [], [], [], []
for mark in range(100, int(total_real_cm), 100):
    # Find which segment this falls in
    cum = 0.0
    for i, length in enumerate(SEGMENT_LENGTHS_CM):
        if cum + length >= mark:
            t = (mark - cum) / length
            p  = positions[i] + t * (positions[i + 1] - positions[i])
            tick_x.append(float(p[0]))
            tick_y.append(float(p[1]))
            tick_z.append(float(p[2]))
            tick_lbl.append(f"{mark} cm")
            break
        cum += length

# ── print summary ─────────────────────────────────────────────────────────────

print(f"{'='*60}")
print(f"  PIPE PATH RECONSTRUCTION SUMMARY")
print(f"{'='*60}")
print(f"  Total distance      : {total_real_cm:.0f} cm  ({total_real_cm/100:.2f} m)")
print(f"  Encoder ticks       : {TOTAL_TICKS}")
print(f"  Calibrated ticks/cm : {TICKS_PER_CM:.4f}  (was 3694/200 = {3694/200:.4f})")
print(f"  IMU samples         : {len(imu)}")
print(f"  Segments            : {len(SEGMENT_LENGTHS_CM)}")
print(f"  Bends               : {len(SEGMENT_LENGTHS_CM) - 1}")
print(f"{'─'*60}")
print(f"  Segment lengths (cm): {SEGMENT_LENGTHS_CM}")
print(f"  Bend positions (cm) : {bend_d}")
print(f"{'='*60}")

# ── plotly figure ─────────────────────────────────────────────────────────────

fig = go.Figure()

# Path — coloured by cumulative distance
fig.add_trace(go.Scatter3d(
    x=path_x, y=path_y, z=path_z,
    mode="lines",
    line=dict(
        color=path_d,
        colorscale=[[0, "#2563eb"], [0.4, "#7c3aed"], [1, "#a21caf"]],
        width=6,
        colorbar=dict(
            title="Distance (cm)",
            thickness=14,
            len=0.6,
            x=1.02,
            tickfont=dict(size=10),
        ),
    ),
    hovertemplate="%{text}<extra></extra>",
    text=[f"{d:.0f} cm" for d in path_d],
    name="Path",
))

# Segment midpoint labels
fig.add_trace(go.Scatter3d(
    x=mid_x, y=mid_y, z=mid_z,
    mode="text",
    text=mid_lbl,
    textposition="middle right",
    textfont=dict(size=11, color="rgba(30,30,30,0.85)", family="Courier New"),
    hoverinfo="skip",
    showlegend=False,
))

# 100 cm tick markers
fig.add_trace(go.Scatter3d(
    x=tick_x, y=tick_y, z=tick_z,
    mode="markers+text",
    marker=dict(size=5, color="rgba(120,120,120,0.6)"),
    text=tick_lbl,
    textposition="top center",
    textfont=dict(size=9, color="rgba(80,80,80,0.75)"),
    hovertemplate="%{text}<extra>distance mark</extra>",
    showlegend=False,
))

# Bend markers
fig.add_trace(go.Scatter3d(
    x=bend_x, y=bend_y, z=bend_z,
    mode="markers+text",
    marker=dict(
        size=10,
        color="#f97316",
        symbol="diamond",
        line=dict(color="white", width=2),
    ),
    text=bend_lbl,
    textposition="top center",
    textfont=dict(size=9, color="#ea6c00"),
    hovertemplate="%{text}<extra>bend</extra>",
    name="Bend",
))

# Start marker
fig.add_trace(go.Scatter3d(
    x=[float(positions[0][0])],
    y=[float(positions[0][1])],
    z=[float(positions[0][2])],
    mode="markers+text",
    marker=dict(size=12, color="#16a34a", symbol="circle", line=dict(color="white", width=2)),
    text=["Start (0 cm)"],
    textposition="top center",
    textfont=dict(size=10, color="#15803d"),
    hovertemplate="Start<extra></extra>",
    name="Start",
))

# End marker
fig.add_trace(go.Scatter3d(
    x=[float(positions[-1][0])],
    y=[float(positions[-1][1])],
    z=[float(positions[-1][2])],
    mode="markers+text",
    marker=dict(size=12, color="#9333ea", symbol="circle", line=dict(color="white", width=2)),
    text=[f"End ({int(total_real_cm)} cm)"],
    textposition="top center",
    textfont=dict(size=10, color="#7e22ce"),
    hovertemplate="End<extra></extra>",
    name="End",
))

# ── layout ────────────────────────────────────────────────────────────────────

fig.update_layout(
    title=dict(
        text="Pipe robot — 3D path reconstruction<br>"
             "<sup>Segment lengths from diagram · IMU gravity for orientation · "
             f"748 cm total · {len(SEGMENT_LENGTHS_CM)-1} bends</sup>",
        font=dict(size=15),
        x=0.5,
        xanchor="center",
    ),
    scene=dict(
        xaxis=dict(title="X (cm)", showgrid=True, zeroline=False),
        yaxis=dict(title="Y (cm)", showgrid=True, zeroline=False),
        zaxis=dict(title="Z (cm)", showgrid=True, zeroline=False),
        aspectmode="data",
        camera=dict(eye=dict(x=1.5, y=1.2, z=0.8)),
    ),
    legend=dict(
        font=dict(size=11),
        borderwidth=1,
        x=0.01,
        y=0.99,
    ),
    margin=dict(l=0, r=80, t=80, b=0),
    width=1000,
    height=750,
)

# ── save and show ─────────────────────────────────────────────────────────────

out_png = "pipe_path_3d.png"
try:
    fig.write_image(out_png, scale=2)
    print(f"\nStatic image saved → {out_png}")
except Exception as e:
    print(f"\nCould not save PNG ({e}). Install kaleido: pip install kaleido")

fig.show()
print("Interactive figure opened in browser.")