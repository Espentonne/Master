"""
thesis_plots_003.py
───────────────────
Generates publication-ready figures for pipe_data_003.csv, including a
ground-truth profile overlay showing the known pipe geometry (nominal
diameter + inserts with rounded edges).

Each insert specifies a diameter RANGE (diam_min_mm / diam_max_mm) which
is drawn as a shaded band with a dashed centre line.  Set both to the
same value for a single line.

Ground truth is fully configurable in the GROUND TRUTH section below.

Figures
-------
  Fig 1  – Full diameter profile with ground truth range overlay
  Fig 2  – Per-sensor radius traces with ground truth range overlay

Usage
-----
    pip install pandas matplotlib numpy scipy
    python thesis_plots_003.py
"""

import os
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy.signal import savgol_filter

# ── paths ─────────────────────────────────────────────────────────────────────
INPUT_FILE = "/Users/espen/Documents/Master/Python/pipe_data_003.csv"
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── calibration ───────────────────────────────────────────────────────────────
CALIBRATION = {
    "hall1": [(142, 16.0), (153, 18.0), (375, 20.0), (508, 22.0), (560, 23.3)],
    "hall2": [(2232,16.0), (1463,18.0), (1185,20.0), (1045,22.0), (987, 23.3)],
    "hall3": [(154, 16.0), (330, 18.0), (475, 20.0), (570, 22.0), (611, 23.3)],
}
RADIUS_OFFSET_MM = -0.6
TICKS_PER_CM     = 3694 / 200
SENSOR_MAX_MM    = 28
SENSOR_MIN_MM    = 15.0
DPI              = 300

# ═══════════════════════════════════════════════════════════════════════════════
# GROUND TRUTH CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
#
# PIPE_NOMINAL_DIAM_MM
#   Inner diameter of the bare pipe (no insert), in mm.
PIPE_NOMINAL_DIAM_MM = 46.0

# INSERTS
#   List of inserts in scanning order.  Each entry is a dict with:
#     start_cm    – position along the scan where the insert begins (cm)
#     length_cm   – physical length of the insert (cm)
#     diam_min_mm – lower bound of effective inner diameter (mm)
#     diam_max_mm – upper bound of effective inner diameter (mm)
#                   (set both equal for a single line instead of a band)
#     label       – short label shown on the plot
#
#   Edge rounding is controlled globally by EDGE_ROUNDING_CM below.
#   Set to 0.0 for perfectly sharp steps.
INSERTS = [
    {
        "start_cm":   132.0,
        "length_cm":    4.0,
        "diam_min_mm": 42,
        "diam_max_mm": 43.8,
        "label": "Insert 1\n(40 mm, Ø 42)",
    },
    {
        "start_cm":   152.0,
        "length_cm":    3.0,
        "diam_min_mm": 42,
        "diam_max_mm": 43.8,
        "label": "Insert 2\n(30 mm, Ø 43.8)",
    },
    {
        "start_cm":   186.0,
        "length_cm":    2.0,
        "diam_min_mm": 42,
        "diam_max_mm": 42,
        "label": "Insert 3\n(20 mm, Ø 20)",
    },
]

# EDGE_ROUNDING_CM
#   Width of the cosine blend at each insert edge (cm).
#   Larger value → smoother/more gradual transition.
#   Should be smaller than the shortest insert length.
EDGE_ROUNDING_CM = 0.2

# ═══════════════════════════════════════════════════════════════════════════════

# ── palette ───────────────────────────────────────────────────────────────────
H1  = "#4a7fc1"
H2  = "#2a9d72"
H3  = "#c4622a"
AVG = "#7c5fc2"
SAT = "#c4622a"
ALT = "#d84040"
GT  = "#222222"   # ground truth colour
GRY = "#888888"
LGT = "#cccccc"
GRD = "#eeeeee"

# ─────────────────────────────────────────────────────────────────────────────
# GROUND TRUTH PROFILE BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def _blend_weight(x, x0, x1, rounding):
    """Cosine blend weight: 0 outside insert region, 1 fully inside."""
    if x <= x0 - rounding or x >= x1 + rounding:
        return 0.0
    elif x0 - rounding < x <= x0 + rounding:
        t = (x - (x0 - rounding)) / (2 * rounding)
        return 0.5 * (1 - np.cos(np.pi * t))
    elif x0 + rounding < x < x1 - rounding:
        return 1.0
    elif x1 - rounding <= x < x1 + rounding:
        t = (x - (x1 - rounding)) / (2 * rounding)
        return 0.5 * (1 + np.cos(np.pi * t))
    return 0.0


def build_ground_truth(pos_arr, nominal_diam=PIPE_NOMINAL_DIAM_MM,
                       inserts=INSERTS, rounding=EDGE_ROUNDING_CM):
    """
    Return (gt_min, gt_max) diameter arrays (mm) sampled at pos_arr (cm).

    Each insert blends between the nominal diameter and its specified
    [diam_min_mm, diam_max_mm] range using a cosine taper at the edges.
    If diam_min_mm == diam_max_mm the band collapses to a single line.
    """
    gt_min = np.full_like(pos_arr, nominal_diam, dtype=float)
    gt_max = np.full_like(pos_arr, nominal_diam, dtype=float)

    for ins in inserts:
        x0        = ins["start_cm"]
        x1        = ins["start_cm"] + ins["length_cm"]
        delta_min = ins["diam_min_mm"] - nominal_diam
        delta_max = ins["diam_max_mm"] - nominal_diam

        for i, x in enumerate(pos_arr):
            w = _blend_weight(x, x0, x1, rounding)
            gt_min[i] += w * delta_min
            gt_max[i] += w * delta_max

    return gt_min, gt_max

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
    d = np.pi / 180.0
    ax, ay = r1 * np.cos(a1 * d), r1 * np.sin(a1 * d)
    bx, by = r2 * np.cos(a2 * d), r2 * np.sin(a2 * d)
    cx, cy = r3 * np.cos(a3 * d), r3 * np.sin(a3 * d)
    D = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(D) < 1e-10:
        return np.nan, np.nan, np.nan
    ux = ((ax**2+ay**2)*(by-cy) + (bx**2+by**2)*(cy-ay) + (cx**2+cy**2)*(ay-by)) / D
    uy = ((ax**2+ay**2)*(cx-bx) + (bx**2+by**2)*(ax-cx) + (cx**2+cy**2)*(bx-ax)) / D
    R  = np.hypot(ax - ux, ay - uy)
    return R, ux, uy


def sg(arr, window=11, poly=2):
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

    e = pd.DataFrame(e_rows)
    e["timestamp_ms"] = pd.to_numeric(e["timestamp_ms"], errors="coerce")
    e["enc_ticks"]    = pd.to_numeric(e["enc_ticks"],    errors="coerce")
    e = (e.dropna(subset=["enc_ticks"])
          .sort_values("timestamp_ms")
          .drop_duplicates("timestamp_ms"))
    ts_arr   = e["timestamp_ms"].values
    tick_arr = e["enc_ticks"].values

    h = pd.DataFrame(h_rows)
    num_cols = ["hall1","hall2","hall3",
                "gyro_x","gyro_y","gyro_z",
                "accel_x","accel_y","accel_z",
                "timestamp_ms"]
    for c in num_cols:
        h[c] = pd.to_numeric(h[c], errors="coerce")
    h = h.sort_values("timestamp_ms").reset_index(drop=True)

    h_cm = np.interp(h["timestamp_ms"].values, ts_arr, tick_arr)
    h["pos_cm"] = (h_cm - tick_arr[0]) / TICKS_PER_CM

    for col in ["hall1", "hall2", "hall3"]:
        h[col + "_mm"] = h[col].apply(
            lambda v: interpolate_cal(CALIBRATION[col], v) - RADIUS_OFFSET_MM
            if pd.notna(v) else np.nan
        )

    res = h.apply(
        lambda r: pd.Series(fit_circle(r["hall1_mm"], r["hall2_mm"], r["hall3_mm"])),
        axis=1
    )
    res.columns = ["pipe_R", "cx", "cy"]
    h = pd.concat([h, res], axis=1)
    h["diam_fit"]    = h["pipe_R"] * 2
    h["tool_offset"] = np.hypot(h["cx"], h["cy"])
    h["diam_naive"]  = h[["hall1_mm","hall2_mm","hall3_mm"]].mean(axis=1) * 2
    h["r_spread"]    = (h[["hall1_mm","hall2_mm","hall3_mm"]].max(axis=1)
                       - h[["hall1_mm","hall2_mm","hall3_mm"]].min(axis=1))
    h["sat1"]    = h["hall1_mm"] >= (SENSOR_MAX_MM - 0.01)
    h["sat2"]    = h["hall2_mm"] <= (SENSOR_MIN_MM + 0.01)
    h["sat3"]    = h["hall3_mm"] >= (SENSOR_MAX_MM - 0.01)
    h["any_sat"] = h["sat1"] | h["sat2"] | h["sat3"]

    return h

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


def savefig(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    print(f"  Saved: {path}")
    plt.close(fig)


def shade_sat(ax, h, alpha=0.12, color=SAT):
    flag = h["any_sat"]
    in_block, x0 = False, None
    for pos, f in zip(h["pos_cm"].values, flag.values):
        if f and not in_block:
            x0, in_block = pos, True
        elif not f and in_block:
            ax.axvspan(x0, pos, alpha=alpha, color=color, linewidth=0, zorder=1)
            in_block = False
    if in_block:
        ax.axvspan(x0, h["pos_cm"].values[-1], alpha=alpha, color=color,
                   linewidth=0, zorder=1)


def add_insert_labels(ax, inserts, y_frac=0.04, fontsize=7):
    """Draw dotted boundary lines and a centred label for each insert."""
    ylim    = ax.get_ylim()
    y_range = ylim[1] - ylim[0]
    for ins in inserts:
        x0   = ins["start_cm"]
        x1   = ins["start_cm"] + ins["length_cm"]
        xmid = (x0 + x1) / 2
        ax.axvline(x0, color=GT, lw=0.6, linestyle=":", alpha=0.4, zorder=2)
        ax.axvline(x1, color=GT, lw=0.6, linestyle=":", alpha=0.4, zorder=2)
        ax.text(xmid, ylim[0] + y_frac * y_range, ins["label"],
                fontsize=fontsize, ha="center", va="bottom",
                color=GT, alpha=0.65, linespacing=1.3)


def plot_gt_band(ax, gt_pos, gt_min, gt_max, label="ground truth range"):
    """Draw the ground truth shaded band + centre dashed line."""
    gt_mid = (gt_min + gt_max) / 2
    ax.fill_between(gt_pos, gt_min, gt_max,
                    alpha=0.20, color=GT, zorder=4, label=label)
    ax.plot(gt_pos, gt_mid,
            lw=1.4, color=GT, linestyle="--", alpha=0.65, zorder=5)

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1 — Diameter profile + ground truth range
# ─────────────────────────────────────────────────────────────────────────────

def fig1_diameter_profile(h):
    fig, ax = plt.subplots(figsize=(12, 4.5))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.13)

    pos  = h["pos_cm"].values
    diam = h["diam_fit"].values
    med  = float(np.nanmedian(diam))
    std  = float(np.nanstd(diam))

    # ── ground truth band ─────────────────────────────────────────────────────
    gt_pos = np.linspace(pos[0], pos[-1], 2000)
    gt_min, gt_max = build_ground_truth(gt_pos)
    plot_gt_band(ax, gt_pos, gt_min, gt_max)

    # ── measured ──────────────────────────────────────────────────────────────
    ax.plot(pos, diam, lw=2.0, color=AVG, zorder=3, label="inner Ø (circle fit)")

    shade_sat(ax, h, alpha=0.10)

    ax.set_xlim(pos[0] - 1, pos[-1] + 1)

    # y-range covers both measurement and GT with padding
    all_y = np.concatenate([diam[np.isfinite(diam)], gt_min, gt_max])
    y_lo  = max(0, np.nanmin(all_y) - 3)
    y_hi  = np.nanmax(all_y) + 3
    ax.set_ylim(y_lo, y_hi)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(2))

    apply_style(ax, ylabel="inner diameter (mm)",
                title="Inner pipe diameter vs scan distance  (with ground truth)")

    add_insert_labels(ax, INSERTS)

    stat_str = (f"n = {len(h)}   median = {med:.2f} mm   σ = {std:.2f} mm   "
                f"min = {np.nanmin(diam):.2f} mm   max = {np.nanmax(diam):.2f} mm   "
                f"nominal Ø = {PIPE_NOMINAL_DIAM_MM} mm")
    fig.text(0.5, 0.01, stat_str, ha="center", fontsize=7.5,
             color="#777777", fontfamily="monospace")

    ax.legend(fontsize=8, framealpha=0.9, loc="upper right")
    savefig(fig, "fig1_diameter_profile_003.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2 — Per-sensor radius traces + ground truth radius range
# ─────────────────────────────────────────────────────────────────────────────

def fig2_per_sensor_radius(h):
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.90, bottom=0.09, hspace=0.10)

    pos = h["pos_cm"].values

    # ground truth in radius (diameter / 2)
    gt_pos = np.linspace(pos[0], pos[-1], 2000)
    gt_dmin, gt_dmax = build_ground_truth(gt_pos)
    gt_rmin, gt_rmax = gt_dmin / 2.0, gt_dmax / 2.0

    sensors = [
        ("hall1_mm", H1, "Hall 1  (0°)"),
        ("hall2_mm", H2, "Hall 2  (120°)"),
        ("hall3_mm", H3, "Hall 3  (240°)"),
    ]
    for ax, (col, color, label) in zip(axes, sensors):
        rv = h[col].values
        ax.plot(pos, rv, lw=1.8, color=color, zorder=2, label=label)

        # ground truth radius band
        plot_gt_band(ax, gt_pos, gt_rmin, gt_rmax, label="ground truth range")

        ax.axhline(SENSOR_MAX_MM, color=LGT, lw=0.8, linestyle="--", zorder=1)
        ax.axhline(SENSOR_MIN_MM, color=LGT, lw=0.8, linestyle="--", zorder=1)
        ax.text(pos[-1] + 0.3, SENSOR_MAX_MM, "max range",
                fontsize=6, color=LGT, va="center")
        ax.text(pos[-1] + 0.3, SENSOR_MIN_MM, "min range",
                fontsize=6, color=LGT, va="center")

        y_lo = max(SENSOR_MIN_MM - 1, np.nanmin(gt_rmin) - 2)
        y_hi = SENSOR_MAX_MM + 1
        ax.set_ylim(y_lo, y_hi)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(2))
        apply_style(ax, ylabel="radius (mm)", title="")
        add_insert_labels(ax, INSERTS)
        ax.legend(fontsize=8.5, loc="upper right", framealpha=0.9)

    axes[0].set_title("Individual sensor radii  (with ground truth range)",
                      fontsize=9, fontstyle="italic", loc="left", pad=4)
    axes[-1].set_xlabel("distance (cm)", fontsize=9)
    savefig(fig, "fig2_per_sensor_radius_003.png")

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
    h = load(INPUT_FILE)
    print(f"  {len(h)} H-rows  |  "
          f"distance {h['pos_cm'].min():.1f} – {h['pos_cm'].max():.1f} cm")

    print("\nGround truth configuration:")
    print(f"  Nominal pipe diameter : {PIPE_NOMINAL_DIAM_MM} mm")
    print(f"  Edge rounding         : {EDGE_ROUNDING_CM} cm")
    for i, ins in enumerate(INSERTS, 1):
        print(f"  Insert {i}: start={ins['start_cm']} cm, "
              f"length={ins['length_cm']} cm, "
              f"Ø {ins['diam_min_mm']}–{ins['diam_max_mm']} mm")

    print("\nGenerating figures …")
    fig1_diameter_profile(h)
    fig2_per_sensor_radius(h)

    print(f"\nDone.  PNGs written to: {OUTPUT_DIR}")