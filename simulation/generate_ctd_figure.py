"""Plot the supplied controlled-tank CTD record and derived sound speed."""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FormatStrFormatter

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.titlesize": 8.6,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 7.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_CSV = BASE_DIR / "data" / "ctd_tank_stability_357d.csv"
OUTPUT_FIGURE = BASE_DIR / "figures" / "fig_ctd_calibration.pdf"
CTD_FIELDS = (
    "temperature_degC",
    "pressure_dBar",
    "conductivity_mS_cm",
    "salinity_permil",
)
ARCHIVED_DEPTH_PER_DBAR = 0.993
STANDARD_ATMOSPHERE_DBAR = 10.1325


def pss78_salinity(C_mScm: np.ndarray, T_C: np.ndarray, P_dbar: np.ndarray) -> np.ndarray:
    """Practical salinity from conductivity (mS/cm), IPTS-68 temperature, and sea pressure."""
    R = C_mScm / 42.914
    c0, c1, c2, c3, c4 = 0.6766097, 2.00564e-2, 1.104259e-4, -6.9698e-7, 1.0031e-9
    rt = c0 + c1 * T_C + c2 * T_C**2 + c3 * T_C**3 + c4 * T_C**4
    e1, e2, e3 = 2.070e-5, -6.370e-10, 3.989e-15
    d1, d2, d3, d4 = 3.426e-2, 4.464e-4, 4.215e-1, -3.107e-3
    Rp = 1.0 + (P_dbar * (e1 + e2 * P_dbar + e3 * P_dbar**2)) / (
        1.0 + d1 * T_C + d2 * T_C**2 + (d3 + d4 * T_C) * R
    )
    Rt = R / (Rp * rt)
    sRt = np.sqrt(np.maximum(Rt, 0.0))
    a = (0.0080, -0.1692, 25.3851, 14.0941, -7.0261, 2.7081)
    b = (0.0005, -0.0056, -0.0066, -0.0375, 0.0636, -0.0144)
    k = 0.0162
    S0 = sum(a[i] * sRt**i for i in range(6))
    dS = ((T_C - 15.0) / (1.0 + k * (T_C - 15.0))) * sum(b[i] * sRt**i for i in range(6))
    return S0 + dS


def mackenzie_sound_speed(T_C: np.ndarray, S_pss78: np.ndarray, D_m: np.ndarray) -> np.ndarray:
    """Mackenzie (1981) nine-term seawater sound-speed equation (m/s)."""
    return (
        1448.96
        + 4.591 * T_C
        - 5.304e-2 * T_C**2
        + 2.374e-4 * T_C**3
        + 1.340 * (S_pss78 - 35.0)
        + 1.630e-2 * D_m
        + 1.675e-7 * D_m**2
        - 1.025e-2 * T_C * (S_pss78 - 35.0)
        - 7.139e-13 * T_C * D_m**3
    )


def rolling_mean(x: np.ndarray, win: int = 168) -> np.ndarray:
    """Centered rolling mean (default 168 h = 7 days) using edge padding."""
    pad_l = win // 2
    pad_r = win - 1 - pad_l
    xp = np.pad(x, (pad_l, pad_r), mode="edge")
    kernel = np.ones(win) / win
    return np.convolve(xp, kernel, mode="valid")


def read_ctd(path: Path):
    """Read the processed CTD record and verify strictly increasing timestamps."""
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 2:
        raise ValueError("CTD data must include at least two observations.")
    times = [datetime.fromisoformat(row["timestamp_iso"]) for row in rows]
    if any(start >= end for start, end in zip(times, times[1:])):
        raise ValueError("CTD timestamps must be in strictly increasing order.")
    channels = [np.array([float(row[field]) for row in rows]) for field in CTD_FIELDS]
    if not np.all(np.isfinite(channels)):
        raise ValueError("CTD data contains a nonfinite measurement.")
    return times, *channels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT_CSV)
    parser.add_argument("--figure", type=Path, default=OUTPUT_FIGURE)
    parser.add_argument("--preview", type=Path, help="Optional PNG preview path.")
    parser.add_argument(
        "--temperature-scale",
        choices=("as-recorded", "its90", "ipts68"),
        default="as-recorded",
        help="Select the PSS-78 temperature convention. Default matches the archived calculation.",
    )
    args = parser.parse_args()
    times, T, P, C, S = read_ctd(args.input)

    # Preserve the archival calculations unless the input temperature scale is supplied.
    # TEOS-10 Manual, Eq. A.1.3: t68 = 1.00024 * t90.
    T_pss = T * 1.00024 if args.temperature_scale == "its90" else T
    pss_label = {
        "as-recorded": "PSS-78, recorded temperature",
        "its90": "PSS-78, ITS-90 converted to IPTS-68",
        "ipts68": "PSS-78, IPTS-68",
    }[args.temperature_scale]
    S_pss = pss78_salinity(C, T_pss, P)
    # Use the documented equivalent-depth conversion for the reported series.
    D_eq = P * ARCHIVED_DEPTH_PER_DBAR
    c_sound = mackenzie_sound_speed(T, S, D_eq)

    # Summary statistics
    days = np.array([(dt - times[0]).total_seconds() / 86400.0 for dt in times])
    drift_T = np.polyfit(days, T, 1)[0] * 365.0
    drift_P = np.polyfit(days, P, 1)[0] * 365.0
    drift_C = np.polyfit(days, C, 1)[0] * 365.0
    drift_S = np.polyfit(days, S, 1)[0] * 365.0
    drift_c = np.polyfit(days, c_sound, 1)[0] * 365.0
    pss_mae = np.mean(np.abs(S - S_pss))
    pss_max = np.max(np.abs(S - S_pss))
    c_spread = c_sound.max() - c_sound.min()
    c_rel_pct = 100.0 * c_spread / c_sound.mean()

    print(f"Processed {len(T)} records from {args.input}.")
    print(f"First and last recorded times: {times[0].isoformat()}, {times[-1].isoformat()}")
    print(f"Temperature: mean={T.mean():.4f} °C, SD={T.std():.4f} °C, trend={drift_T:+.4f} °C/yr")
    print(f"Pressure: mean={P.mean():.3f} dbar, SD={P.std():.3f} dbar, trend={drift_P:+.3f} dbar/yr")
    print(f"Conductivity: mean={C.mean():.4f} mS/cm, SD={C.std():.4f} mS/cm, trend={drift_C:+.4f} mS/cm/yr")
    print(f"Salinity: mean={S.mean():.4f}, SD={S.std():.4f}, trend={drift_S:+.4f}/yr")
    print(f"  {pss_label}: MAE={pss_mae:.7f}, maximum absolute difference={pss_max:.7f}")
    print(f"Derived sound speed: mean={c_sound.mean():.3f} m/s, SD={c_sound.std():.3f} m/s")
    print(f"  Range={c_spread:.3f} m/s ({c_rel_pct:.4f}%), annualized trend={drift_c:+.4f} m/s/yr")
    if np.all(P >= STANDARD_ATMOSPHERE_DBAR):
        pressure_offset_depth = (P - STANDARD_ATMOSPHERE_DBAR) * ARCHIVED_DEPTH_PER_DBAR
        c_if_absolute = mackenzie_sound_speed(T, S, pressure_offset_depth)
        print(f"Absolute-pressure sensitivity at fixed salinity: {(c_if_absolute - c_sound).mean():+.4f} m/s")

    # Rolling 7-day means and linear trends
    T_roll = rolling_mean(T, 168)
    P_roll = rolling_mean(P, 168)
    S_roll = rolling_mean(S, 168)
    S_pss_roll = rolling_mean(S_pss, 168)
    c_roll = rolling_mean(c_sound, 168)

    T_fit = np.polyval(np.polyfit(days, T, 1), days)
    P_fit = np.polyval(np.polyfit(days, P, 1), days)
    c_fit = np.polyval(np.polyfit(days, c_sound, 1), days)

    # 2x2 summary figure
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.95), sharex=True, dpi=300)
    fig.subplots_adjust(left=0.105, right=0.98, top=0.93, bottom=0.125, hspace=0.28, wspace=0.31)

    c_raw = "#A6CEE3"
    c_main = "#1F4E79"
    c_trend = "#C0392B"
    c_alt = "#2E8B57"

    # (a) Temperature
    ax = axes[0, 0]
    ax.plot(times, T, color=c_raw, lw=0.45, alpha=0.85, label=f"Observations ($n={len(T)}$)")
    ax.plot(times, T_roll, color=c_main, lw=1.2, label="168-sample mean")
    ax.plot(times, T_fit, color=c_trend, lw=1.0, ls="--", label=f"Trend: {drift_T:+.4f} °C/yr")
    ax.set_ylabel("Temperature (°C)")
    ax.set_ylim(2.344, 2.380)
    ax.set_title("(a) Recorded temperature", fontweight="bold", pad=4)
    ax.grid(True, ls=":", lw=0.5, alpha=0.65)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", borderpad=0.25, labelspacing=0.18)
    ax.text(
        0.03, 0.77,
        f"Mean = {T.mean():.4f} °C\nSD = {T.std():.4f} °C",
        transform=ax.transAxes, fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92),
    )

    # (b) Recorded pressure
    ax = axes[0, 1]
    ax.plot(times, P, color="#FDBF6F", lw=0.45, alpha=0.85, label="Observations")
    ax.plot(times, P_roll, color="#B35900", lw=1.2, label="168-sample mean")
    ax.plot(times, P_fit, color=c_trend, lw=1.0, ls="--", label=f"Trend: {drift_P:+.3f} dbar/yr")
    ax.set_ylabel("Pressure (dbar)")
    ax.set_ylim(14.38, 14.70)
    ax.set_title("(b) Recorded pressure", fontweight="bold", pad=4)
    ax.grid(True, ls=":", lw=0.5, alpha=0.65)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", borderpad=0.25, labelspacing=0.18)
    ax.text(
        0.03, 0.08,
        f"Mean = {P.mean():.3f} dbar\nSD = {P.std():.3f} dbar",
        transform=ax.transAxes, fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92),
    )

    # (c) Salinity & PSS-78 check
    ax = axes[1, 0]
    ax.plot(times, S, color="#B2DF8A", lw=0.45, alpha=0.85, label="Recorded salinity")
    ax.plot(times, S_roll, color=c_alt, lw=1.2, label="Recorded 168-sample mean")
    ax.plot(times, S_pss_roll, color="#5E3C99", lw=1.0, ls="-.", label="Recomputed 168-sample mean")
    ax.set_ylabel("Practical salinity (PSS-78)")
    ax.set_ylim(36.333, 36.354)
    ax.set_title("(c) Practical salinity consistency", fontweight="bold", pad=4)
    ax.grid(True, ls=":", lw=0.5, alpha=0.65)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", borderpad=0.25, labelspacing=0.18)
    ax.text(
        0.03, 0.77,
        f"Mean = {S.mean():.4f}, SD = {S.std():.4f}\nRecomputation MAE = {pss_mae:.5f}",
        transform=ax.transAxes, fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92),
    )

    # (d) Propagated Mackenzie Sound Velocity
    ax = axes[1, 1]
    ax.plot(times, c_sound, color="#CAB2D6", lw=0.45, alpha=0.85, label="Hourly $c(T,S,z)$")
    ax.plot(times, c_roll, color="#4A1486", lw=1.2, label="168-sample mean")
    ax.plot(times, c_fit, color=c_trend, lw=1.0, ls="--", label=f"Trend: {drift_c:+.3f} m/s/yr")
    ax.set_ylabel("Sound speed (m/s)")
    ax.set_ylim(1461.40, 1461.60)
    ax.set_yticks([1461.40, 1461.44, 1461.48, 1461.52, 1461.56, 1461.60])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_title("(d) Mackenzie-derived local sound speed", fontweight="bold", pad=4)
    ax.grid(True, ls=":", lw=0.5, alpha=0.65)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", borderpad=0.25, labelspacing=0.18)
    ax.text(
        0.03, 0.06,
        f"Mean = {c_sound.mean():.3f} m/s, SD = {c_sound.std():.3f} m/s\nRecord range = {c_spread:.3f} m/s ({c_rel_pct:.4f}%)",
        transform=ax.transAxes, fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92),
    )

    # Shared date formatting on bottom row
    for ax in axes[1, :]:
        ax.set_xlabel("Date (nominally hourly observations)")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        for lbl in ax.get_xticklabels():
            lbl.set_rotation(25)
            lbl.set_ha("right")

    for ax in axes.flat:
        ax.tick_params(direction="in", top=True, right=True, length=2.8, width=0.7)
        for sp in ax.spines.values():
            sp.set_linewidth(0.75)

    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure)
    print(f"Figure: {args.figure}")
    if args.preview:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.preview, dpi=220)
        print(f"Preview: {args.preview}")
    plt.close(fig)


if __name__ == "__main__":
    main()
