"""Visualisasi Matplotlib bertema gelap."""
from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BG, PANEL, TEXT, MUTED = "#0B0F17", "#131A26", "#E6EAF2", "#8A94A7"
GREEN, BLUE, ROSE, AMBER = "#6EE7B7", "#60A5FA", "#FB7185", "#FBBF24"


def _style(ax):
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_color("#243044")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(TEXT)


def _fig(w=6, h=4):
    fig, ax = plt.subplots(figsize=(w, h), dpi=130)
    fig.patch.set_facecolor(BG)
    _style(ax)
    return fig, ax


def scatter_plot(x, y, inside, pi_est):
    fig, ax = _fig(5.2, 5.2)
    ax.scatter(x[inside], y[inside], s=4, c=GREEN, alpha=0.85, linewidths=0, label="Di dalam")
    ax.scatter(x[~inside], y[~inside], s=4, c=ROSE, alpha=0.85, linewidths=0, label="Di luar")
    t = np.linspace(0, math.pi / 2, 200)
    ax.plot(np.cos(t), np.sin(t), color=TEXT, lw=1.4)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_title(f"{len(x):,} titik sampel  |  π ≈ {pi_est:.6f}", fontsize=11, pad=10)
    leg = ax.legend(loc="upper right", facecolor=PANEL, edgecolor="#243044", fontsize=8, markerscale=3)
    for t_ in leg.get_texts():
        t_.set_color(TEXT)
    fig.tight_layout()
    return fig


def time_bar(serial_s, parallel_s, workers):
    fig, ax = _fig(5.2, 4)
    labels = ["Serial\n(1 proses)", f"Parallel\n({workers} worker)"]
    vals = [serial_s, parallel_s]
    bars = ax.bar(labels, vals, color=[BLUE, GREEN], width=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}s", ha="center", va="bottom",
                color=TEXT, fontsize=10, fontweight="bold")
    ax.set_ylabel("Waktu eksekusi (detik)")
    ax.set_title("Perbandingan waktu eksekusi", fontsize=11, pad=10)
    ax.set_ylim(0, max(vals) * 1.18)
    ax.grid(axis="y", color="#243044", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def scaling_plot(workers, speedups):
    fig, ax = _fig(5.2, 4)
    ax.plot(workers, workers, "--", color=MUTED, lw=1.2, label="Ideal (linear)")
    ax.plot(workers, speedups, "-o", color=AMBER, lw=2, label="Aktual")
    for w, s in zip(workers, speedups):
        ax.annotate(f"{s:.2f}×", (w, s), textcoords="offset points", xytext=(0, 8),
                    ha="center", color=TEXT, fontsize=8)
    ax.set_xticks(workers)
    ax.set_xlabel("Jumlah worker")
    ax.set_ylabel("Speedup (×)")
    ax.set_title("Skalabilitas terhadap jumlah worker", fontsize=11, pad=10)
    ax.grid(color="#243044", lw=0.6)
    ax.set_axisbelow(True)
    leg = ax.legend(facecolor=PANEL, edgecolor="#243044", fontsize=8)
    for t_ in leg.get_texts():
        t_.set_color(TEXT)
    fig.tight_layout()
    return fig


def speedup_bar(speedup, workers):
    """Speedup Parallel dibanding Serial (=1×), dengan garis speedup ideal."""
    fig, ax = _fig(5.2, 4)
    labels = ["Serial\n(1 proses)", f"Parallel\n({workers} worker)"]
    vals = [1.0, speedup]
    colors = [BLUE, GREEN if speedup >= 1 else ROSE]
    bars = ax.bar(labels, vals, color=colors, width=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}×", ha="center", va="bottom",
                color=TEXT, fontsize=10, fontweight="bold")
    ax.axhline(1.0, color=MUTED, lw=1, ls=":")
    ax.axhline(workers, color=AMBER, lw=1.2, ls="--")
    ax.text(1.48, workers, f"ideal {workers}×", color=AMBER, fontsize=8, va="bottom", ha="right")
    ax.set_ylabel("Speedup (×)")
    ax.set_title("Speedup Parallel vs Serial", fontsize=11, pad=10)
    ax.set_ylim(0, max(max(vals), workers) * 1.18)
    ax.grid(axis="y", color="#243044", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def scaling_time_plot(workers, times):
    """Waktu eksekusi terhadap jumlah worker (benchmark skalabilitas)."""
    fig, ax = _fig(5.2, 4)
    ax.plot(workers, times, "-o", color=GREEN, lw=2)
    for w, t in zip(workers, times):
        ax.annotate(f"{t:.2f}s", (w, t), textcoords="offset points", xytext=(0, 8),
                    ha="center", color=TEXT, fontsize=8)
    ax.set_xticks(workers)
    ax.set_xlabel("Jumlah worker")
    ax.set_ylabel("Waktu eksekusi (detik)")
    ax.set_title("Waktu eksekusi vs jumlah worker", fontsize=11, pad=10)
    ax.set_ylim(0, max(times) * 1.2)
    ax.grid(color="#243044", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig
