"""
thesis_plots_003.py
───────────────────
Generates six publication-ready figures for thesis discussion of
pipe_data_003.csv.  Each figure is saved as a separate high-resolution
PNG (300 dpi) so they can be dropped directly into a document.

Figures
-------
  Fig 1  – Full diameter profile (circle-fit) with anomaly annotations
  Fig 2  – Per-sensor radius traces: arm independence & saturation
  Fig 3  – Naive-average vs circle-fit diameter & correction magnitude
  Fig 4  – Tool off-centre distance vs position (tool eccentricity)
  Fig 5  – Motion quality: scan speed, angular velocity, linear acceleration
  Fig 6  – Inter-sensor spread as a proxy for arm-flex and obstacle events

Usage
-----
    pip install pandas matplotlib numpy scipy
    python thesis_plots_003.py

Output PNGs land next to this script (or change OUTPUT_DIR below).
"""

import os
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from scipy.signal import savgol_filter

# ── paths ─────────────────────────────────────────────────────────────────────
INPUT_FILE = "/Users/espen/Documents/Master/Python/pipe_data_012.csv"
INPUT_FILE2 = "/Users/espen/Documents/Master/Python/pipe_data_016.csv"
INPUT_FILE3 = "/Users/espen/Documents/Master/Python/pipe_data_017.csv"
INPUT_FILE_LAB = "/Users/espen/Documents/Master/Python/pipe_data_003.csv"
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))   # same folder as script

# ── calibration ───────────────────────────────────────────────────────────────
CALIBRATION = {
    "hall1": [(142, 16.0), (153, 18.0), (375, 20.0), (508, 22.0), (560, 23.3)],
    "hall2": [(2232,16.0), (1463,18.0), (1185,20.0), (1045,22.0), (987, 23.3)],
    "hall3": [(154, 16.0), (330, 18.0), (475, 20.0), (570, 22.0), (611, 23.3)],
}
RADIUS_OFFSET_MM = 0
TICKS_PER_CM     = 3694 / 200
SENSOR_MAX_MM    = 28
SENSOR_MIN_MM    = 15.0
DPI              = 300

# ── palette ───────────────────────────────────────────────────────────────────
H1  = "#4a7fc1"   # blue
H2  = "#2a9d72"   # green
H3  = "#c4622a"   # orange
AVG = "#7c5fc2"   # purple
MED = "#b8960a"   # amber
SAT = "#c4622a"   # orange-red for saturation
ALT = "#d84040"   # red for anomalies
GRY = "#888888"
LGT = "#cccccc"
GRD = "#eeeeee"

# ── colours for files 012 / 016 / 017 ────────────────────────────────────────
FILE_COLORS = {
    "012": "#7c5fc2",   # purple  (AVG)
    "016": "#4a7fc1",   # blue    (H1)
    "017": "#c4622a",   # orange  (H3)
}


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING & PROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def interpolate_cal(cal_points, count):
    s = sorted(cal_points, key=lambda p: p[0])
    if count <= s[0][0]:
        (c0, r0), (c1, r1) = s[0], s[1]
    elif count >= s[-1][0]:
        (c0, r0), (c1, r1) = s[-2], s[-1]
    else:
        for i in range(len(s) - 1):
            if s[i][0] <= count <= s[i + 1][0]:
                (c0, r0), (c1, r1) = s[i], s[i + 1]
                break
    return r0 + (count - c0) * (r1 - r0) / (c1 - c0)


def fit_circle(r1, r2, r3, a1=0.0, a2=120.0, a3=240.0):
    """3-point circle fit through radial measurements. Returns (R, cx, cy)."""
    d = np.pi / 180.0
    ax, ay = r1 * np.cos(a1 * d), r1 * np.sin(a1 * d)
    bx, by = r2 * np.cos(a2 * d), r2 * np.sin(a2 * d)
    cx, cy = r3 * np.cos(a3 * d), r3 * np.sin(a3 * d)
    D = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(D) < 1e-10:
        return np.nan, np.nan, np.nan
    ux = ((ax**2 + ay**2) * (by - cy) + (bx**2 + by**2) * (cy - ay) + (cx**2 + cy**2) * (ay - by)) / D
    uy = ((ax**2 + ay**2) * (cx - bx) + (bx**2 + by**2) * (ax - cx) + (cx**2 + cy**2) * (bx - ax)) / D
    R  = np.hypot(ax - ux, ay - uy)
    return R, ux, uy


def sg(arr, window=11, poly=2):
    """Savitzky-Golay smoothing. Falls back gracefully for short arrays."""
    arr = np.asarray(arr, dtype=float)
    if len(arr) < window:
        return arr
    return savgol_filter(arr, window_length=window, polyorder=poly)


def load(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Cannot find: {path}")

    rows   = list(csv.DictReader(open(path, newline="")))
    h_rows = [r for r in rows if r["type"] == "H"]
    e_rows = [r for r in rows if r["type"] == "E"]

    # ── encoder → position ────────────────────────────────────────────────────
    e = pd.DataFrame(e_rows)
    e["timestamp_ms"] = pd.to_numeric(e["timestamp_ms"], errors="coerce")
    e["enc_ticks"]    = pd.to_numeric(e["enc_ticks"],    errors="coerce")
    e = e.dropna(subset=["enc_ticks"]).sort_values("timestamp_ms").drop_duplicates("timestamp_ms")
    ts_arr   = e["timestamp_ms"].values
    tick_arr = e["enc_ticks"].values

    # ── Hall / IMU rows ───────────────────────────────────────────────────────
    h = pd.DataFrame(h_rows)
    num_cols = ["hall1","hall2","hall3",
                "gyro_x","gyro_y","gyro_z",
                "accel_x","accel_y","accel_z",
                "mag_x","mag_y","mag_z",
                "grav_x","grav_y","grav_z","timestamp_ms"]
    for c in num_cols:
        h[c] = pd.to_numeric(h[c], errors="coerce")
    h = h.sort_values("timestamp_ms").reset_index(drop=True)

    # map to distance
    h_cm = np.interp(h["timestamp_ms"].values, ts_arr, tick_arr)
    h["pos_cm"] = (h_cm - tick_arr[0]) / TICKS_PER_CM

    # calibrate hall counts → mm
    for col in ["hall1", "hall2", "hall3"]:
        h[col + "_mm"] = h[col].apply(
            lambda v: interpolate_cal(CALIBRATION[col], v) - RADIUS_OFFSET_MM
            if pd.notna(v) else np.nan
        )

    # circle fit
    res = h.apply(
        lambda r: pd.Series(fit_circle(r["hall1_mm"], r["hall2_mm"], r["hall3_mm"])),
        axis=1
    )
    res.columns = ["pipe_R", "cx", "cy"]
    h = pd.concat([h, res], axis=1)
    h["diam_fit"]    = h["pipe_R"] * 2
    h["tool_offset"] = np.hypot(h["cx"], h["cy"])

    # naive average for comparison
    h["diam_naive"]  = h[["hall1_mm","hall2_mm","hall3_mm"]].mean(axis=1) * 2
    h["diam_err"]    = h["diam_fit"] - h["diam_naive"]

    # sensor spread and saturation flags
    h["r_spread"] = (h[["hall1_mm","hall2_mm","hall3_mm"]].max(axis=1)
                   - h[["hall1_mm","hall2_mm","hall3_mm"]].min(axis=1))
    h["sat1"] = h["hall1_mm"] >= (SENSOR_MAX_MM - 0.01)
    h["sat2"] = h["hall2_mm"] <= (SENSOR_MIN_MM + 0.01)
    h["sat3"] = h["hall3_mm"] >= (SENSOR_MAX_MM - 0.01)
    h["any_sat"] = h["sat1"] | h["sat2"] | h["sat3"]

    # IMU derived
    h["gyro_mag"]  = np.sqrt(h["gyro_x"]**2  + h["gyro_y"]**2  + h["gyro_z"]**2)
    h["accel_mag"] = np.sqrt(h["accel_x"]**2 + h["accel_y"]**2 + h["accel_z"]**2)

    # ── scan speed from encoder ───────────────────────────────────────────────
    dt_ms  = np.diff(ts_arr)
    d_tick = np.diff(tick_arr)
    fwd    = (dt_ms > 10) & (d_tick >= 0)
    spd_cms = (d_tick[fwd] / TICKS_PER_CM) / (dt_ms[fwd] / 1000.0)
    spd_pos = np.interp(
        (ts_arr[:-1][fwd] + ts_arr[1:][fwd]) / 2,
        ts_arr,
        (tick_arr - tick_arr[0]) / TICKS_PER_CM
    )
    speed = pd.DataFrame({"pos_cm": spd_pos, "speed_cms": spd_cms})

    return h, speed


# ─────────────────────────────────────────────────────────────────────────────
# SHARED STYLE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def apply_style(ax, xlabel="distance (cm)", ylabel="", title=""):
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    if title:
        ax.set_title(title, fontsize=9, fontstyle="italic", loc="left", pad=4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(LGT)
    ax.spines["bottom"].set_color(LGT)
    ax.tick_params(colors="#555555", labelsize=8)
    ax.grid(True, color=GRD, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.xaxis.set_minor_locator(mticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(mticker.AutoMinorLocator())


def savefig(fig, name, tight=True):
    path = os.path.join(OUTPUT_DIR, name)
    if tight:
        fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    else:
        fig.savefig(path, dpi=DPI, facecolor="white")
    print(f"  Saved: {path}")
    plt.close(fig)


def shade_sat(ax, h, which="any", alpha=0.12, color=SAT):
    """Shade x-regions where sensors are saturated."""
    flag = {"any": h["any_sat"], "1": h["sat1"], "2": h["sat2"], "3": h["sat3"]}.get(which, h["any_sat"])
    in_block = False
    x0 = None
    for i, (pos, f) in enumerate(zip(h["pos_cm"].values, flag.values)):
        if f and not in_block:
            x0, in_block = pos, True
        elif not f and in_block:
            ax.axvspan(x0, pos, alpha=alpha, color=color, linewidth=0, zorder=1)
            in_block = False
    if in_block:
        ax.axvspan(x0, h["pos_cm"].values[-1], alpha=alpha, color=color, linewidth=0, zorder=1)


def annotate_event(ax, x, label, yrel=0.92, color=ALT, fontsize=7.5):
    ax.axvline(x, color=color, lw=0.8, linestyle=":", alpha=0.7, zorder=3)
    ax.text(x + 0.5, ax.get_ylim()[0] + yrel * (ax.get_ylim()[1] - ax.get_ylim()[0]),
            label, fontsize=fontsize, color=color, rotation=90, va="top", ha="left")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1 — Full diameter profile
# ─────────────────────────────────────────────────────────────────────────────

def fig1_diameter_profile(h, h2=None, h3=None):
    datasets = [
        (h,  FILE_COLORS["012"], "012"),
        (h2, FILE_COLORS["016"], "016"),
        (h3, FILE_COLORS["017"], "017"),
    ]
    datasets = [(d, c, lbl) for d, c, lbl in datasets if d is not None]
    n = len(datasets)

    fig, axes = plt.subplots(n, 1, figsize=(12, 3.0 * n), sharex=False)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.90, bottom=0.09, hspace=0.10)
    if n == 1:
        axes = [axes]

    for ax, (d, color, lbl) in zip(axes, datasets):
        pos  = d["pos_cm"].values
        diam = d["diam_fit"].values
        med  = float(np.nanmedian(diam))
        std  = float(np.nanstd(diam))

        ax.plot(pos, sg(diam, 13), lw=1.8, color=color, zorder=2,
                label=f"inner Ø {lbl} (circle fit, smoothed)")

        shade_sat(ax, d, color=SAT, alpha=0.10)

        ax.set_xlim(pos[0] - 1, pos[-1] + 1)
        ax.set_ylim(34, 50)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(1))
        apply_style(ax, ylabel="inner diameter (mm)", title="")
        ax.legend(fontsize=8.5, loc="upper right", framealpha=0.9)

        stat_str = (f"n={len(d)}  median={med:.2f} mm  σ={std:.2f} mm  "
                    f"min={np.nanmin(diam):.2f} mm  max={np.nanmax(diam):.2f} mm")
        ax.text(0.01, 0.04, stat_str, transform=ax.transAxes, fontsize=7,
                color="#777777", fontfamily="monospace", va="bottom")

    axes[0].set_title(
        "Inner pipe diameter vs scan distance",
        fontsize=9, fontstyle="italic", loc="left", pad=4
    )
    axes[-1].set_xlabel("distance (cm)", fontsize=9)

    savefig(fig, "fig1_diameter_profile.png")

def fig1_diameter_profile_lab(h):
    fig, ax = plt.subplots(figsize=(12, 4.5))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.13)

    pos  = h["pos_cm"].values
    diam = h["diam_fit"].values
    med  = float(np.nanmedian(diam))
    std  = float(np.nanstd(diam))

    
    # raw + smoothed
    ax.plot(pos, diam,           lw=2.0, color=AVG, zorder=2, label="inner Ø (circle fit)")
 

    # saturation shading
    shade_sat(ax, h, color=SAT, alpha=0.10)

    
    ax.set_xlim(pos[0] - 1, pos[-1] + 1)
    ax.set_ylim(34, 50)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(1))

    apply_style(ax, ylabel="inner diameter (mm)",
                title="Inner pipe diameter vs scan distance")

    # stat box
    stat_str = (f"n = {len(h)}   median = {med:.2f} mm   σ = {std:.2f} mm   "
                f"min = {np.nanmin(diam):.2f} mm   max = {np.nanmax(diam):.2f} mm")
    fig.text(0.5, 0.01, stat_str, ha="center", fontsize=7.5,
             color="#777777", fontfamily="monospace")

    ax.legend(fontsize=8, framealpha=0.9, loc="upper left")
    savefig(fig, "fig1_diameter_profile_lab.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2 — Per-sensor radius traces
# ─────────────────────────────────────────────────────────────────────────────

def fig2_per_sensor_radius(h, h2=None, h3=None):
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.90, bottom=0.09, hspace=0.10)

    pos = h["pos_cm"].values
    sensors = [
        ("hall1_mm", "sat1", H1, "Hall 1  (0°)"),
        ("hall2_mm", "sat2", H2, "Hall 2  (120°)"),
        ("hall3_mm", "sat3", H3, "Hall 3  (240°)"),
    ]

    for ax, (col, satcol, color, label) in zip(axes, sensors):
        rv = h[col].values
        ax.plot(pos, rv, lw=1.8, color=color, zorder=2, label=label + " (012)")
        if h2 is not None:
            ax.plot(h2["pos_cm"].values, h2[col].values, lw=1.8, color=color, zorder=2,
                    linestyle="--", alpha=0.7, label=label + " (016)")
        if h3 is not None:
            ax.plot(h3["pos_cm"].values, h3[col].values, lw=1.8, color=color, zorder=2,
                    linestyle=":", alpha=0.7, label=label + " (017)")

        # saturation ceiling / floor lines
        ax.axhline(SENSOR_MAX_MM, color=LGT, lw=0.8, linestyle="--", zorder=1)
        ax.axhline(SENSOR_MIN_MM, color=LGT, lw=0.8, linestyle="--", zorder=1)
        ax.text(pos[-1] + 0.3, SENSOR_MAX_MM, "max range", fontsize=6, color=LGT, va="center")
        ax.text(pos[-1] + 0.3, SENSOR_MIN_MM, "min range", fontsize=6, color=LGT, va="center")

        ax.set_ylim(13.5, 28)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(2))
        apply_style(ax, ylabel="radius (mm)", title="")
        ax.legend(fontsize=8.5, loc="upper right", framealpha=0.9)

    axes[0].set_title(
        "Individual sensor radii  ",
        fontsize=9, fontstyle="italic", loc="left", pad=4
    )
    axes[-1].set_xlabel("distance (cm)", fontsize=9)

    
    
    savefig(fig, "fig2_per_sensor_radius.png")


def fig2_per_sensor_radius_lab(h):
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.90, bottom=0.09, hspace=0.10)

    pos = h["pos_cm"].values
    sensors = [
        ("hall1_mm", "sat1", H1, "Hall 1  (0°)"),
        ("hall2_mm", "sat2", H2, "Hall 2  (120°)"),
        ("hall3_mm", "sat3", H3, "Hall 3  (240°)"),
    ]

    for ax, (col, satcol, color, label) in zip(axes, sensors):
        rv = h[col].values
        ax.plot(pos, rv,          lw=1.8, color=color, zorder=2, label=label)

        # saturation ceiling / floor lines
        ax.axhline(SENSOR_MAX_MM, color=LGT, lw=0.8, linestyle="--", zorder=1)
        ax.axhline(SENSOR_MIN_MM, color=LGT, lw=0.8, linestyle="--", zorder=1)
        ax.text(pos[-1] + 0.3, SENSOR_MAX_MM, "max range", fontsize=6, color=LGT, va="center")
        ax.text(pos[-1] + 0.3, SENSOR_MIN_MM, "min range", fontsize=6, color=LGT, va="center")

    

        ax.set_ylim(13.5, 28)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(2))
        apply_style(ax, ylabel="radius (mm)", title="")
        ax.legend(fontsize=8.5, loc="upper right", framealpha=0.9)

    axes[0].set_title(
        "Individual sensor radii  ",
        fontsize=9, fontstyle="italic", loc="left", pad=4
    )
    axes[-1].set_xlabel("distance (cm)", fontsize=9)

    
    
    savefig(fig, "fig2_per_sensor_radius_lab.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 3 — Naive average vs circle-fit diameter
# ─────────────────────────────────────────────────────────────────────────────

def fig3_naive_vs_fit(h):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.90, bottom=0.09, hspace=0.12)

    pos   = h["pos_cm"].values
    d_fit = h["diam_fit"].values
    d_nav = h["diam_naive"].values
    err   = h["diam_err"].values   # fit − naive (positive → fit is larger)

    # Panel A: both diameter traces
    ax1.plot(pos, d_nav,           lw=0.7, alpha=0.4,  color=GRY,  zorder=2, label="naive avg (r̄ × 2)")
    ax1.plot(pos, sg(d_nav, 13),   lw=1.5, color=GRY,  zorder=3, linestyle="--")
    ax1.plot(pos, d_fit,           lw=0.7, alpha=0.25, color=AVG,  zorder=2)
    ax1.plot(pos, sg(d_fit, 13),   lw=2.0, color=AVG,  zorder=4, label="circle fit")

    shade_sat(ax1, h, alpha=0.08)
    ax1.set_ylim(39.5, 48.5)
    ax1.yaxis.set_major_locator(mticker.MultipleLocator(1))
    apply_style(ax1, ylabel="diameter (mm)", title="")
    ax1.legend(fontsize=8.5, framealpha=0.9, loc="upper left")
    ax1.set_title(
        "Fig. 3 — Naive-average vs 3-point circle-fit diameter  "
        "(lower panel shows signed correction)",
        fontsize=9, fontstyle="italic", loc="left", pad=4
    )

    # Panel B: correction magnitude
    ax2.axhline(0, color=LGT, lw=0.8, zorder=1)
    ax2.fill_between(pos, err, 0,
                     where=(err >= 0), alpha=0.45, color=AVG, zorder=2,
                     label="fit > naive")
    ax2.fill_between(pos, err, 0,
                     where=(err < 0),  alpha=0.45, color=ALT, zorder=2,
                     label="fit < naive")
    ax2.plot(pos, sg(err, 13), lw=1.4, color="#333333", alpha=0.7, zorder=3)

    shade_sat(ax2, h, alpha=0.08)
    ax2.set_ylim(-0.25, 0.25)
    apply_style(ax2, xlabel="distance (cm)", ylabel="correction (mm)")
    ax2.legend(fontsize=8.5, framealpha=0.9, loc="upper left")

    note = (f"Max correction = {err.max():.3f} mm  at {h.loc[h['diam_err'].idxmax(),'pos_cm']:.1f} cm  "
            f"(tool offset = {h.loc[h['diam_err'].idxmax(),'tool_offset']:.2f} mm).  "
            "Correction scales with off-centre distance; negligible when tool is centred.")
    fig.text(0.5, 0.01, note, ha="center", fontsize=7.5, color="#777777",
             fontfamily="monospace", style="italic")
    savefig(fig, "fig3_naive_vs_fit.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 4 — Tool eccentricity (off-centre distance)
# ─────────────────────────────────────────────────────────────────────────────

def fig4_tool_offset(h):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.90, bottom=0.09, hspace=0.12)

    pos    = h["pos_cm"].values
    offset = h["tool_offset"].values
    cx     = h["cx"].values
    cy     = h["cy"].values

    # Panel A: total offset magnitude
    ax1.plot(pos, offset,           lw=0.6, alpha=0.25, color=AVG, zorder=2)
    ax1.plot(pos, sg(offset, 13),   lw=2.0, color=AVG, zorder=3,
             label="tool offset from pipe centre")

    # threshold
    med_off = float(np.nanmedian(offset))
    ax1.axhline(med_off, color=MED, lw=0.9, linestyle="--", alpha=0.8,
                label=f"median  {med_off:.2f} mm")

    shade_sat(ax1, h, alpha=0.08)
    ax1.set_ylim(0, offset.max() * 1.15)
    apply_style(ax1, ylabel="offset (mm)",
                title="Fig. 4 — Tool eccentricity: distance of tool centre from pipe centre")
    ax1.legend(fontsize=8.5, framealpha=0.9)

    # Panel B: cx, cy components (shows direction)
    ax2.axhline(0, color=LGT, lw=0.7, zorder=1)
    ax2.plot(pos, cx,          lw=0.6, alpha=0.20, color=H1, zorder=2)
    ax2.plot(pos, sg(cx, 13),  lw=1.6, color=H1, zorder=3, label="cx  (Hall-1 axis)")
    ax2.plot(pos, cy,          lw=0.6, alpha=0.20, color=H2, zorder=2)
    ax2.plot(pos, sg(cy, 13),  lw=1.6, color=H2, zorder=3, label="cy  (Hall-2 axis)")

    shade_sat(ax2, h, alpha=0.08)
    lim = max(abs(cx).max(), abs(cy).max()) * 1.15
    ax2.set_ylim(-lim, lim)
    apply_style(ax2, xlabel="distance (cm)", ylabel="component (mm)")
    ax2.legend(fontsize=8.5, framealpha=0.9)

    note = (f"Mean offset = {offset.mean():.2f} mm,  max = {offset.max():.2f} mm.  "
            "Persistent offset in cy indicates the tool ran consistently off-centre "
            "toward the Hall-2 sensor throughout the scan.")
    fig.text(0.5, 0.01, note, ha="center", fontsize=7.5, color="#777777",
             fontfamily="monospace", style="italic")
    savefig(fig, "fig4_tool_offset.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 5 — Motion quality
# ─────────────────────────────────────────────────────────────────────────────

def fig5_motion_quality(h, speed):
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.90, bottom=0.09, hspace=0.10)
    ax1, ax2, ax3 = axes

    pos = h["pos_cm"].values

    # ── scan speed ─────────────────────────────────────────────────────────────
    sp = speed["speed_cms"].values
    pp = speed["pos_cm"].values
    sp_med = float(np.nanmedian(sp))

    ax1.plot(pp, sp, lw=0.6, alpha=0.30, color=GRY, zorder=2)
    ax1.plot(pp, sg(sp, 21), lw=1.8, color="#4a7fc1", zorder=3, label="scan speed")
    ax1.axhline(sp_med, color=MED, lw=0.9, linestyle="--", alpha=0.8,
                label=f"median  {sp_med:.2f} cm/s")
    # highlight high variance (jerk)
    sp_std = float(np.nanstd(sp))
    ax1.axhline(sp_med + 2 * sp_std, color=ALT, lw=0.7, linestyle=":", alpha=0.6, label="median ± 2σ")
    ax1.axhline(max(0, sp_med - 2 * sp_std), color=ALT, lw=0.7, linestyle=":", alpha=0.6)

    shade_sat(ax1, h, alpha=0.08)
    ax1.set_ylim(0, sp.max() * 1.25)
    apply_style(ax1, ylabel="speed (cm/s)", title="")
    ax1.legend(fontsize=8, framealpha=0.9, loc="upper right", ncol=3)
    ax1.set_title(
        "Motion quality: scan speed, angular velocity, linear acceleration",
        fontsize=9, fontstyle="italic", loc="left", pad=4
    )

    # ── angular velocity magnitude ─────────────────────────────────────────────
    gm = h["gyro_mag"].values
    ax2.plot(pos, gm,           lw=0.6, alpha=0.30, color=GRY,  zorder=2)
    ax2.plot(pos, sg(gm, 13),   lw=1.8, color=H3,   zorder=3, label="|ω| angular velocity")

    # mark large events
    thresh_g = 0.5
    big = h[h["gyro_mag"] > thresh_g]
    ax2.scatter(big["pos_cm"], big["gyro_mag"], s=18, color=ALT, zorder=5,
                marker="^", label=f">  {thresh_g} rad/s")
    ax2.axhline(thresh_g, color=ALT, lw=0.7, linestyle=":", alpha=0.5)

    shade_sat(ax2, h, alpha=0.08)
    ax2.set_ylim(0, gm.max() * 1.15)
    apply_style(ax2, ylabel="|ω|  (rad/s)")
    ax2.legend(fontsize=8, framealpha=0.9, loc="upper right")

    # ── linear acceleration magnitude ──────────────────────────────────────────
    am = h["accel_mag"].values
    ax3.plot(pos, am,           lw=0.6, alpha=0.30, color=GRY, zorder=2)
    ax3.plot(pos, sg(am, 13),   lw=1.8, color=H2,   zorder=3, label="|a| linear acceleration")

    # gravity reference
    ax3.axhline(9.81, color=MED, lw=0.8, linestyle="--", alpha=0.7, label="g = 9.81 m/s²")

    big_a = h[h["accel_mag"] > 12]
    ax3.scatter(big_a["pos_cm"], big_a["accel_mag"], s=18, color=ALT, zorder=5,
                marker="^", label="> 12 m/s²")

    shade_sat(ax3, h, alpha=0.08)
    ax3.set_ylim(0, am.max() * 1.10)
    apply_style(ax3, xlabel="distance (cm)", ylabel="|a|  (m/s²)")
    ax3.legend(fontsize=8, framealpha=0.9, loc="upper right")

   
    savefig(fig, "fig5_motion_quality.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 6 — Inter-sensor spread (arm flex & obstacle proxy)
# ─────────────────────────────────────────────────────────────────────────────

def fig6_sensor_spread(h):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.90, bottom=0.09, hspace=0.12)

    pos    = h["pos_cm"].values
    spread = h["r_spread"].values
    offset = h["tool_offset"].values
    gm     = h["gyro_mag"].values

    # Panel A: spread with gyro overlay
    color_spread = "#c4622a"
    ax1.plot(pos, spread,          lw=0.6, alpha=0.22, color=color_spread, zorder=2)
    ax1.plot(pos, sg(spread, 13),  lw=2.0, color=color_spread, zorder=3,
             label="inter-sensor spread (max r − min r)")

    ax1_r = ax1.twinx()
    ax1_r.plot(pos, sg(gm, 13), lw=1.2, color=AVG, alpha=0.7, linestyle="--",
               label="|ω| (right axis)")
    ax1_r.set_ylabel("|ω|  (rad/s)", fontsize=8, color=AVG)
    ax1_r.tick_params(colors=AVG, labelsize=8)
    ax1_r.set_ylim(0, gm.max() * 1.5)
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color(AVG)

    shade_sat(ax1, h, alpha=0.09)
    ax1.set_ylim(0, spread.max() * 1.15)
    apply_style(ax1, ylabel="spread (mm)",
                title="Fig. 6 — Inter-sensor spread  (proxy for arm compliance and obstacle contact)")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8, framealpha=0.9)

    # Panel B: spread vs tool offset scatter — coloured by position
    sc = ax2.scatter(offset, spread, c=pos, cmap="plasma", s=5, alpha=0.55,
                     zorder=3, rasterized=True)
    cb = fig.colorbar(sc, ax=ax2, pad=0.01, shrink=0.85)
    cb.set_label("position (cm)", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    # linear fit
    mask = np.isfinite(offset) & np.isfinite(spread)
    m, b = np.polyfit(offset[mask], spread[mask], 1)
    x_line = np.linspace(offset[mask].min(), offset[mask].max(), 200)
    ax2.plot(x_line, m * x_line + b, color=ALT, lw=1.5, zorder=4,
             label=f"linear fit  slope = {m:.2f}")

    corr = float(np.corrcoef(offset[mask], spread[mask])[0, 1])
    ax2.text(0.98, 0.95, f"r = {corr:.3f}", transform=ax2.transAxes,
             fontsize=8, ha="right", va="top", color=ALT)

    apply_style(ax2, xlabel="tool offset from pipe centre (mm)",
                ylabel="inter-sensor spread (mm)")
    ax2.legend(fontsize=8, framealpha=0.9)

    note = (f"Spread correlates strongly with tool eccentricity (r = {corr:.3f}): "
            "when the tool runs off-centre, one arm reads a shorter radius while the "
            "opposite reads a longer one, increasing spread without any change in pipe geometry.  "
            "Transient spread spikes indicate individual arms contacting obstacles.")
    fig.text(0.5, 0.01, note, ha="center", fontsize=7.5, color="#777777",
             fontfamily="monospace", style="italic")
    savefig(fig, "fig6_sensor_spread.png")


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor":   "white",
        "font.family":      "monospace",
        "font.size":        9,
        "savefig.facecolor":"white",
    })

    print(f"Loading  {INPUT_FILE}")
    h, speed = load(INPUT_FILE)
    print(f"  {len(h)} H-rows  |  "
          f"{len(speed)} speed samples  |  "
          f"distance {h['pos_cm'].min():.1f} – {h['pos_cm'].max():.1f} cm")

    print(f"Loading  {INPUT_FILE2}")
    h2, speed2 = load(INPUT_FILE2)
    print(f"  {len(h2)} H-rows  |  "
          f"{len(speed2)} speed samples  |  "
          f"distance {h2['pos_cm'].min():.1f} – {h2['pos_cm'].max():.1f} cm")

    print(f"Loading  {INPUT_FILE3}")
    h3, speed3 = load(INPUT_FILE3)
    print(f"  {len(h3)} H-rows  |  "
          f"{len(speed3)} speed samples  |  "
          f"distance {h3['pos_cm'].min():.1f} – {h3['pos_cm'].max():.1f} cm")

    hlab, speedlab = load(INPUT_FILE_LAB)
    print(f"  {len(hlab)} H-rows  |  "
          f"{len(speedlab)} speed samples  |  "
          f"distance {hlab['pos_cm'].min():.1f} – {hlab['pos_cm'].max():.1f} cm")


    print("\nGenerating figures …")
    fig1_diameter_profile(h, h2, h3)
    fig2_per_sensor_radius(h, h2, h3)
    fig1_diameter_profile_lab(hlab)
    fig2_per_sensor_radius_lab(hlab)
    fig5_motion_quality(hlab, speedlab)
   

    print("\nDone.  Four PNG files written to:")
    print(f"  {OUTPUT_DIR}")