"""Plot the original small-weight masks and the density of every layer."""

import argparse
import csv
from pathlib import Path

import numpy as np
from locality import DEPTH, RESULTS
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import PercentFormatter

INK, SUB = "#102F41", "#496378"
COLORS = {8: "#785BA9", 14: "#00786A", 32: "#2A56AE"}


def plot(folder):
    with (folder / "layers.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["cut_log2"] == "-10"]
    sizes = sorted({int(r["size"]) for r in rows})
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#AEC0CC",
            "svg.hashsalt": "qscale-small-base",
        }
    )
    fig, axes = plt.subplots(
        len(sizes), 3, squeeze=False, figsize=(12, 1.9 + 2.15 * len(sizes))
    )
    fig.subplots_adjust(
        left=0.092,
        right=0.982,
        top=1 - 1.41 / fig.get_figheight(),
        bottom=0.56 / fig.get_figheight(),
        hspace=0.25,
        wspace=0.05,
    )
    fig.text(
        0.025,
        1 - 0.40 / fig.get_figheight(),
        "Small weights in Qwen3 MLP projections",
        weight="bold",
        fontsize=17,
    )
    fig.text(
        0.026,
        1 - 0.76 / fig.get_figheight(),
        "Dark pixels mark |base weight| < 2⁻¹⁰.   Each window shows rows 0–127 and columns 0–255 in the stored matrix.",
        color=SUB,
        fontsize=10.5,
    )
    cmap = ListedColormap(["#EFF4F6", "#00655E"])
    with np.load(folder / "windows.npz", allow_pickle=False) as masks:
        for j, size in enumerate(sizes):
            axes[j, 0].set_ylabel(
                f"{size}B",
                rotation=0,
                ha="right",
                va="center",
                labelpad=12,
                fontsize=13,
                weight="bold",
            )
            for k, (layer, p) in enumerate(
                ((2, "gate"), (2, "down"), (DEPTH[size] // 2, "gate"))
            ):
                ax = axes[j, k]
                bits = np.unpackbits(masks[f"{size}.{layer}.{p}"], axis=1)
                ax.imshow(bits, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                ax.set_title(
                    f"{p.title()}   ·   Layer {layer}",
                    loc="left",
                    fontsize=10.5,
                    weight="bold",
                )
                ax.set_title(
                    f"{bits.mean():.1%}", loc="right", fontsize=10.5, color=SUB
                )
    fig.text(
        0.026,
        0.03,
        "Percentages refer to the displayed windows.   Layer indices start at zero.",
        color=SUB,
        fontsize=10,
    )
    save(fig, folder / "windows")

    fig, axes = plt.subplots(
        len(sizes), 1, figsize=(11, 1.65 * len(sizes) + 1.5), squeeze=False
    )
    fig.subplots_adjust(
        left=0.105,
        right=0.977,
        top=1 - 0.92 / fig.get_figheight(),
        bottom=0.6 / fig.get_figheight(),
        hspace=0.32,
    )
    fig.text(
        0.038,
        1 - 0.39 / fig.get_figheight(),
        "Share of small base weights by layer",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.038,
        1 - 0.69 / fig.get_figheight(),
        "All seven linear projections per layer, weighted by element count.   Small weights have magnitude below 2⁻¹⁰.",
        color=SUB,
        fontsize=10.5,
    )
    for i, size in enumerate(sizes):
        ax = axes[i, 0]
        group = [r for r in rows if int(r["size"]) == size]
        values = [float(r["small_pct"]) for r in group]
        early = sum(float(r["share_of_small_pct"]) for r in group[1:6])
        peak = int(np.argmax(values))
        ax.bar(range(len(values)), values, width=0.82, color=COLORS[size])
        ax.text(
            peak + 2.2,
            31,
            f"Layer {peak} peak    {values[peak]:.2f}%",
            va="center",
            weight="bold",
            color=COLORS[size],
        )
        ax.text(
            62.8,
            31,
            f"Layers 1–5 hold {early:.2f}% of all small weights",
            ha="right",
            va="center",
            color=SUB,
            fontsize=10.5,
        )
        ax.set_xlim(-0.65, 63.7)
        ax.set_ylim(0, 44)
        ax.set_ylabel(
            f"{size}B",
            rotation=0,
            ha="right",
            va="center",
            labelpad=12,
            fontsize=12,
            weight="bold",
        )
        ax.set_yticks([0, 20, 40])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.set_xticks(
            [0, 5, 10, 15, 20, 25, 30, *range(35, len(values) - 2, 5), len(values) - 1]
        )
        ax.tick_params(length=0, colors=SUB, labelsize=9.5, pad=4)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_bounds(-0.5, len(values) - 0.5)
        ax.set_axisbelow(True)
        ax.hlines([20, 40], -0.5, len(values) - 0.5, color="#DBE5EB", lw=0.8, zorder=0)
    axes[-1, 0].set_xlabel("Layer index", labelpad=6)
    save(fig, folder / "layers")


def save(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=180)
    fig.savefig(path.with_suffix(".svg"), metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, nargs="?", default=RESULTS / "qscale/locality"
    )
    plot(parser.parse_args().folder)
