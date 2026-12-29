"""Conditional CDF of the absolute reference weight at distances above 127 ULP."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import NullLocator, PercentFormatter
from ulp_magnitude import DATA, MAG, SMALL, vectors

INK, MUTED = "#112D42", "#4F6575"
TEAL, BLUE, ORANGE, PURPLE = "#007667", "#2959B8", "#C35716", "#8052A9"


def cdf(freq):
    # At each representable BF16 threshold t, count |base| strictly below t.
    return np.r_[0, freq.cumsum()] * 100 / freq.sum()


def panel(ax, size):
    with np.load(DATA / str(size) / "ulp_magnitude.npz", allow_pickle=False) as raw:
        models = {k: vectors(raw[k]) for k in raw.files if k != "s11"}
    all_weights = next(iter(models.values()))["elements"]
    tails = {k: h["ulp_gt127"] for k, h in models.items()}
    total = sum(tails.values())
    lines = [
        ("All base weights", all_weights, MUTED, (0, (4, 3)), "D"),
        ("Large differences", total, TEAL if size == 14 else BLUE, "-", "o"),
    ]
    if size == 32:
        lines.extend(
            [
                ("Without S09", total - tails["s09"], PURPLE, (0, (6, 2)), "s"),
                ("S09 only", tails["s09"], ORANGE, "-", "^"),
            ]
        )

    ax.set_title(
        f"Qwen3-{size}B   ·   {len(tails)} fine-tunes",
        fontsize=12,
        fontweight="bold",
        loc="left",
        pad=11,
    )
    ax.set_xscale("log", base=2)
    powers = np.arange(-18, -2, 2)
    ax.set_xticks(np.exp2(powers), [rf"$2^{{{p}}}$" for p in powers])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(2**-19, 2**-3)
    ax.set_ylim(-2, 103)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.tick_params(length=0, colors=MUTED, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DCE5EB", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axvline(MAG[SMALL], color="#718EA2", lw=1, ls=(0, (3, 3)))
    ax.set_xlabel("Base weight magnitude threshold t", labelpad=7)
    ax.text(
        1,
        -0.28,
        "Below 2⁻¹⁰",
        ha="right",
        transform=ax.transAxes,
        fontsize=9.5,
        color=MUTED,
    )
    idx = np.arange((127 - 19) << 7, ((127 - 3) << 7) + 1)
    for i, (name, freq, color, style, mark) in enumerate(lines):
        y = cdf(freq)
        ax.step(MAG[idx], y[idx], where="pre", lw=2.2, color=color, ls=style)
        ax.plot(
            MAG[SMALL],
            y[SMALL],
            marker=mark,
            ms=7.5,
            color=color,
            mec="white",
            mew=1.0,
            zorder=5,
        )
        key_y = -0.355 - 0.088 * i
        ax.plot(
            [0, 0.045, 0.09],
            [key_y] * 3,
            color=color,
            ls=style,
            lw=2.1,
            marker=mark,
            ms=6,
            markevery=[1],
            transform=ax.transAxes,
            clip_on=False,
        )
        ax.text(0.115, key_y, name, va="center", transform=ax.transAxes)
        ax.text(
            1,
            key_y,
            f"{y[SMALL]:.2f}%",
            va="center",
            ha="right",
            color=color,
            weight="bold",
            transform=ax.transAxes,
        )


def main():
    plt.rcParams.update(
        {
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#AEBEC9",
            "svg.hashsalt": "ulp-magnitude",
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.8))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.78, bottom=0.35, wspace=0.2)
    fig.text(
        0.032,
        0.926,
        "Base weight magnitudes at large ULP differences",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.033,
        0.868,
        "Large differences exceed 127 BF16 ULP.   "
        "Each curve is normalized by its own number of weights.",
        color=MUTED,
        fontsize=10.5,
    )
    axes[0].set_ylabel("Cumulative share below t", labelpad=9)
    panel(axes[0], 14)
    panel(axes[1], 32)
    fig.savefig(DATA / "ulp_magnitude.png", dpi=200)
    fig.savefig(DATA / "ulp_magnitude.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
