"""Create separate publication-ready ECG panels b-e from the usable session."""

from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.signal import butter, find_peaks, sosfiltfilt


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "20260730_173214_TEST" / "data.h5"
OUT = ROOT / "ecg_panels_separate"

SALMON = "#E9A18F"
SALMON_DARK = "#C96F61"
SALMON_LIGHT = "#F4D8CF"
BLUE = "#87A9D5"
BLUE_LIGHT = "#DCE7F5"
INK = "#222222"
GRAY = "#6C6C6C"


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#555555")
    ax.spines["bottom"].set_color("#555555")
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(direction="out", length=3, width=0.65, colors=INK, labelsize=7)
    ax.grid(False)


def label(ax, letter):
    ax.text(-0.105, 1.03, letter, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=12, fontweight="bold", color="black", clip_on=False)


def save(fig, stem):
    fig.savefig(OUT / f"{stem}_600dpi.png", dpi=600, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def detect(ecg, fs):
    noise = np.median(np.abs(ecg - np.median(ecg))) / 0.6745
    peaks, _ = find_peaks(-ecg, distance=int(0.075 * fs), prominence=3 * noise)
    return peaks


def main(*, manuscript_annotations=False):
    OUT.mkdir(exist_ok=True)
    from analysis import analyze, export_csv
    analysis = analyze(DATA)
    export_csv(analysis, OUT / 'plot_data')
    ts, fs, ecg = analysis['ts'], analysis['fs'], analysis['ecg']
    stable, st, sp, gp = [analysis[k] for k in ('stable','st','sp','gp')]

    mpl.rcParams.update({
        "font.family": "Arial",
        "font.size": 8,
        "axes.labelcolor": INK,
        "text.color": INK,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })

    # c — enlarged morphology and detection.
    a, b = 304.0, 305.2
    ii = np.flatnonzero((ts >= ts[0] + a) & (ts <= ts[0] + b))
    tt = ts[ii] - ts[ii[0]]
    pp = gp[(gp >= ii[0]) & (gp <= ii[-1])]
    pt = ts[pp] - ts[ii[0]]
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    ax.plot(tt, ecg[ii], color=SALMON_DARK, lw=1.05)
    ax.set(xlim=(0, 1.2), xlabel="Time (s)", ylabel="ECG amplitude (µV)")
    ax.set_title("ECG morphology", fontsize=8, pad=7)
    if manuscript_annotations:
        amplitudes = ecg[pp]
        ax.scatter(pt, amplitudes, color=BLUE, s=19, linewidths=0, zorder=4)
        qrs_index = int(np.argmin(np.abs(pt - 0.259)))
        rr_index = int(np.argmin(np.abs(pt[:-1] - 0.37)))
        # The box highlights the example beat in the layout. It is a visual callout.
        ax.add_patch(Rectangle((pt[qrs_index] - .07, -24), .13, 31.8,
                               fill=False, color=BLUE, linestyle="--", linewidth=.85))
        ax.text(pt[qrs_index], 8, "QRS complex", color=BLUE,
                ha="center", va="bottom", fontsize=7.1, fontweight="bold")
        t1, t2 = pt[rr_index:rr_index + 2]
        y = float(min(amplitudes[rr_index:rr_index + 2]))
        ax.annotate("", (t1, y), (t2, y), arrowprops={"arrowstyle": "<->", "color": BLUE, "lw": .8})
        ax.text((t1 + t2) / 2, y - .6, "RR interval", color=BLUE, ha="center",
                va="top", fontsize=7.1, fontweight="bold")
        peak = int(np.argmin(np.abs(pt - .925)))
        ax.annotate("R peak", (pt[peak], amplitudes[peak]), xytext=(4, 0),
                    textcoords="offset points", va="center", color=BLUE,
                    fontsize=7.1, fontweight="bold")
    style(ax)
    fig.tight_layout(pad=0.9)
    save(fig, "Fig6_c_ecg_morphology")

    # d — R-peak-aligned cycles.
    cycles, ct = analysis['cycles'], analysis['ct']
    mean, sd = cycles.mean(0), cycles.std(0, ddof=1)
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    for k, cyc in enumerate(cycles):
        ax.plot(ct, cyc, color=SALMON, alpha=0.30, lw=0.55,
                label="Individual cardiac cycles" if k == 0 else None)
    ax.fill_between(ct, mean - sd, mean + sd, color=SALMON_LIGHT, lw=0,
                    label="Mean ± SD")
    ax.plot(ct, mean, color=SALMON_DARK, lw=1.6, label="Mean waveform")
    ax.set(xlabel="Time from R peak (ms)", ylabel="ECG amplitude (µV)")
    ax.set_title("R-peak-aligned ECG waveforms", fontsize=8, pad=7)
    if manuscript_annotations:
        ax.axvline(0, color=BLUE, linestyle="--", linewidth=.85, zorder=1)
        ax.text(-36, -14.8, "R peak", color=BLUE, fontsize=10, fontweight="bold")
    ax.legend(frameon=False, loc="lower right", fontsize=6.5, handlelength=1.5)
    style(ax)
    fig.tight_layout(pad=0.9)
    save(fig, "Fig6_b_aligned_cycles")

    # e — two descriptive subplots from the one recording session.
    rr = np.diff(sp) / fs
    ok = (rr >= 0.075) & (rr <= 0.20)
    rr = rr[ok]
    hr = 60 / rr
    ht = st[sp[1:]][ok]
    fig1, ax1 = plt.subplots(figsize=(3.125, 2.75))
    fig2, ax2 = plt.subplots(figsize=(3.125, 2.75))
    ax1.plot(ht, hr, color=SALMON_DARK, lw=0.75)
    ax1.fill_between(ht, hr, np.median(hr), color=SALMON_LIGHT, alpha=0.34, lw=0)
    ax1.axhline(np.median(hr), color=BLUE, lw=0.8, ls="--", label="Median")
    ax1.set(xlabel="Time (s)", ylabel="Heart rate (beats min$^{-1}$)")
    ax1.set_title("Instantaneous heart rate", fontsize=8, pad=7)
    ax1.legend(frameon=False, fontsize=6.5, loc="lower right")
    style(ax1)

    bins = np.arange(np.floor(np.min(rr * 1000)) - 0.5,
                     np.ceil(np.max(rr * 1000)) + 1.5, 1)
    ax2.hist(rr * 1000, bins=bins, color=SALMON_LIGHT,
             edgecolor=SALMON_DARK, linewidth=0.55)
    ax2.axvline(np.median(rr * 1000), color=BLUE, lw=0.9, ls="--")
    ax2.set(xlabel="RR interval (ms)", ylabel="Count")
    ax2.set_title("RR-interval distribution", fontsize=8, pad=7)
    style(ax2)
    fig1.tight_layout(pad=0.9)
    fig2.tight_layout(pad=0.9)
    save(fig1, "Fig6_e_instantaneous_heart_rate")
    save(fig2, "Fig6_d_rr_distribution")

    print(f"Created separate panels in: {OUT}")


if __name__ == "__main__":
    main()
