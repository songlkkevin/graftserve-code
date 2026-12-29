"""Plot the empirical absolute BF16 ULP CDF of the frozen Qwen3 samples."""

import csv
import gzip
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import NullLocator, PercentFormatter

ROOT = Path(__file__).resolve().parents[3] / "results"
OUT = ROOT / "qscale"
STYLE = {
    14: ("#007667", "o"),
    32: ("#2959B8", "s"),
    8: ("#C35716", "^"),
}
INK = "#142F43"
MUTED = "#485F71"


def read_counts(size):
    folder = ROOT / "q8_survey" if size == 8 else OUT / str(size)
    with (folder / "ulp_models.csv").open() as f:
        summaries = {r["model"]: r for r in csv.DictReader(f)}
    names = [f"s{i:02}" for i in range(1, 11) if (size, i) != (32, 8)]
    counts = {m: np.zeros(65536, np.int64) for m in names}
    with gzip.open(folder / "ulp_hist.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            name = row["model"]
            if size == 32 and name == "s11":
                continue
            h = counts[name]
            i, n = int(row["abs_ulp"]), int(row["count"])
            if not 0 <= i < len(h) or h[i] or n <= 0:
                raise ValueError(row)
            h[i] = n
    pooled = "all" if size == 8 else "original_valid"
    for name, h in [*counts.items(), (pooled, sum(counts.values()))]:
        row = summaries[name]
        c = h.cumsum()
        if c[-1] != int(row["elements"]) or c[32767] != c[-1]:
            raise ValueError((size, name, "total or plotting range"))
        for field, p in zip(
            ("p50", "p90", "p95", "p99", "p999", "max"), (500, 900, 950, 990, 999, 1000)
        ):
            if c.searchsorted((p * c[-1] + 999) // 1000) != int(row["abs_" + field]):
                raise ValueError((size, name, field))
    return counts


def panel(ax, curves, powers, cutoff, bottom, title):
    ticks = np.array([2**k - 1 for k in powers])
    lo, hi = ticks[0], ticks[-1]
    # The axis is log2(1+t) so the mass at t=0 stays visible.
    ax.set_xscale("log", base=2)
    ax.set_xlim((lo + 1) / 1.08, (hi + 1) * 1.08)
    ax.set_xticks(ticks + 1, [f"{x:,}" for x in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    step = 10 if bottom < 90 else (2 if bottom == 90 else 1)
    ax.set_ylim(bottom - (100 - bottom) * 0.035, 100 + (100 - bottom) * 0.025)
    ax.set_yticks(range(bottom, 101, step))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlabel("Absolute ULP distance", labelpad=9)
    ax.set_title(title, loc="left", pad=12, fontweight="bold", fontsize=12)
    ax.grid(axis="y", color="#DCE5EB", lw=0.8)
    ax.axvline(cutoff + 1, color="#8292A0", lw=1, ls=(0, (3, 3)))
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=7, colors=MUTED)
    # Keep the key clear of horizontal grid lines.
    ax.add_patch(
        plt.Rectangle(
            (0.606, 0.042),
            0.394,
            0.4,
            transform=ax.transAxes,
            facecolor=ax.get_facecolor(),
            edgecolor="none",
            zorder=1.8,
        )
    )
    ax.text(
        0.94,
        0.365,
        f"CDF at {cutoff} ULP",
        transform=ax.transAxes,
        color=MUTED,
        ha="right",
        fontsize=10,
    )
    for j, (size, (color, marker)) in enumerate(STYLE.items()):
        c = curves[size]
        # Do not interpolate or sample along the logarithmic axis.
        x = np.unique(np.r_[lo, np.flatnonzero(np.diff(c[lo : hi + 1])) + lo + 1, hi])
        ax.step(x + 1, c[x], where="post", lw=2.1, color=color)
        points = [lo, cutoff] if lo == 0 else [cutoff]
        ax.plot(
            np.array(points) + 1,
            c[points],
            ls="none",
            marker=marker,
            color=color,
            ms=7,
            mec="white",
            mew=0.9,
            clip_on=False,
        )
        y = 0.285 - 0.092 * j
        ax.plot(
            [0.635, 0.6625, 0.69],
            [y] * 3,
            color=color,
            lw=2.1,
            marker=marker,
            markevery=[1],
            ms=6,
            transform=ax.transAxes,
        )
        ax.text(
            0.712,
            y,
            f"{size}B",
            transform=ax.transAxes,
            color=color,
            va="center",
            fontsize=10.5,
            weight="bold",
        )
        ax.text(
            0.94,
            y,
            f"{c[cutoff]:.2f}%",
            transform=ax.transAxes,
            color=INK,
            ha="right",
            va="center",
            fontsize=10.5,
        )


def plot(data, sensitivity=False):
    omit = {(8, "s01"), (32, "s09")} if sensitivity else set()
    curves = {}
    labels = []
    for size, counts in data.items():
        keep = [v for m, v in counts.items() if (size, m) not in omit]
        c = sum(keep).cumsum()
        curves[size] = c * 100.0 / c[-1]
        labels.append(f"{size}B (n={len(keep)})")
    fig, axes = plt.subplots(1, 2, figsize=(12.3, 5.65))
    fig.subplots_adjust(left=0.077, right=0.962, top=0.74, bottom=0.20, wspace=0.218)
    fig.text(
        0.032,
        0.915,
        "Qwen3   /   Empirical CDF of absolute BF16 ULP distance",
        fontsize=17,
        weight="bold",
    )
    sample = (
        "Excluding 8B FormalMath and 32B VeriThoughts"
        if sensitivity
        else "Original valid fine-tunes"
    )
    fig.text(
        0.033,
        0.853,
        sample + "     ·     " + "     ".join(labels),
        fontsize=11,
        color=MUTED,
    )
    panel(axes[0], curves, range(6), 7, 30, "Small distances")
    panel(
        axes[1],
        curves,
        range(5, 16, 2),
        127,
        96 if sensitivity else 90,
        "Upper tail  ·  enlarged y-axis",
    )
    axes[0].set_ylabel("Cumulative share of weights", labelpad=9)
    fig.text(
        0.033,
        0.040,
        "All linear layers relative to the official checkpoint of each size.   "
        "Horizontal spacing follows log₂(1 + distance).",
        fontsize=9.5,
        color=MUTED,
    )
    stem = "ulp_cdf_sensitivity" if sensitivity else "ulp_cdf"
    fig.savefig(OUT / f"{stem}.png", dpi=200)
    fig.savefig(OUT / f"{stem}.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#AEBEC9",
            "svg.hashsalt": "qscale-ulp",
            "font.family": "DejaVu Sans",
            "font.size": 10,
        }
    )
    data = {size: read_counts(size) for size in (8, 14, 32)}
    plot(data)
    plot(data, sensitivity=True)
