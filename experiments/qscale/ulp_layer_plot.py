"""Layer contributions pooled by large ULP count and normalized per fine-tune."""

import csv

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator, PercentFormatter
from ulp_layer_profile import OUT, check

INK, MUTED = "#102F41", "#486273"
SMALL, REST = "#00796E", "#8DADC9"


def panel(axes, records, size):
    groups = {}
    for row in records:
        if int(row["size"]) == size:
            groups.setdefault(row["group"], []).append(row)
    ids = [f"s{i:02}" for i in range(1, 11) if (size, i) != (32, 8)]
    depth = len(groups["original_valid"])
    x = np.arange(depth)
    ticks = [*range(0, depth - 2, 5), depth - 1]

    def values(name, field):
        check([int(r["layer"]) for r in groups[name]] == x.tolist(), name)
        return np.array([int(r[field]) for r in groups[name]], np.int64)

    total = values("original_valid", "gt127")
    small = values("original_valid", "small_gt127")
    by_model = np.stack([values(k, "gt127") for k in ids])
    check(np.array_equal(total, by_model.sum(0)) and (small <= total).all(), size)
    top, bottom = axes
    top.set_title(
        f"Qwen3-{size}B   ·   {len(ids)} fine-tunes",
        loc="left",
        weight="bold",
        fontsize=12.5,
        pad=10,
    )
    share = 100 * total / total.sum()
    base = 100 * small / total.sum()
    top.bar(x, base, width=0.88, color=SMALL)
    top.bar(x, share - base, bottom=base, width=0.88, color=REST)
    top.axhline(100 / depth, color=INK, lw=1.25, ls=(0, (4, 3)))
    peak = int(total.argmax())
    top.text(
        peak + 1.35,
        share[peak] if size == 14 else share[peak] - 0.22,
        f"Layer {peak}   ·   {share[peak]:.2f}%",
        va="center",
        weight="bold",
        fontsize=10.5,
    )
    top.set_ylim(0, 7.65 if size == 14 else 3.35)
    top.set_yticks([0, 2, 4, 6] if size == 14 else [0, 1, 2, 3])
    top.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    top.spines[["top", "right", "left"]].set_visible(False)
    top.set_axisbelow(True)
    top.grid(axis="y", lw=0.65, color="#DCE5EB")
    ratios = by_model / by_model.mean(axis=1, keepdims=True)
    heat = bottom.imshow(
        ratios,
        cmap="RdBu_r",
        norm=LogNorm(0.2, 5),
        aspect="auto",
        interpolation="nearest",
    )
    bottom.set_yticks(np.arange(len(ids)), [k.upper() for k in ids])
    for i in range(1, len(ids)):
        bottom.axhline(i - 0.5, color="white", lw=1)
    bottom.set_xlabel("Layer index", labelpad=6)
    for ax in axes:
        ax.set_xticks(ticks)
        ax.set_xlim(-0.5, depth - 0.5)
        ax.tick_params(length=0, colors=MUTED, pad=5, labelsize=9.5)
    return heat


def main():
    with (OUT / "tail_layers.csv").open() as f:
        records = list(csv.DictReader(f))
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#BBCBD7",
            "svg.hashsalt": "layer-tail",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.subplots_adjust(
        top=0.785, left=0.075, right=0.975, bottom=0.164, wspace=0.16, hspace=0.45
    )
    fig.text(
        0.034,
        0.936,
        "Where do large BF16 differences occur?",
        weight="bold",
        fontsize=17,
    )
    fig.text(
        0.035,
        0.89,
        "Each bar shows one layer’s share of all differences above 127 ULP.   Bars sum to 100% per model size.",
        color=MUTED,
        fontsize=11,
    )
    handles = [
        Patch(color=SMALL, label="Base magnitude < 2⁻¹⁰"),
        Patch(color=REST, label="Base magnitude ≥ 2⁻¹⁰"),
        Line2D(
            [], [], color=INK, lw=1.25, ls=(0, (4, 3)), label="Equal share per layer"
        ),
    ]
    fig.legend(
        handles=handles,
        loc="center right",
        bbox_to_anchor=(0.98, 0.837),
        ncol=3,
        frameon=False,
        fontsize=9.5,
        handlelength=1.7,
        columnspacing=1.4,
    )
    for i, size in enumerate((14, 32)):
        heat = panel(axes[:, i], records, size)
    fig.text(0.035, 0.469, "Per fine-tune", fontsize=12, weight="bold")
    fig.text(
        0.174,
        0.469,
        "Each cell is the layer’s count divided by the mean count per layer in that fine-tune.",
        color=MUTED,
        fontsize=10.5,
    )
    cb = fig.colorbar(
        heat, cax=fig.add_axes([0.305, 0.061, 0.39, 0.018]), orientation="horizontal"
    )
    cb.set_ticks([0.2, 0.5, 1, 2, 5], labels=["0.2×", "0.5×", "1× mean", "2×", "5×"])
    cb.ax.xaxis.set_minor_locator(NullLocator())
    cb.ax.tick_params(length=0, pad=4, colors=MUTED, labelsize=9.5)
    fig.savefig(OUT / "ulp_by_layer.png", dpi=170)
    fig.savefig(OUT / "ulp_by_layer.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
