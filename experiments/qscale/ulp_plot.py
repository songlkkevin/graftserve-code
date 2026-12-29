"""Render per-model probability masses and pooled quantiles from the two CSVs."""

import argparse
import csv
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Rectangle

ENDS = (0, 1, 3, 7, 15, 31, 63, 127, 1023, 65535)
LABELS = (
    "0",
    "1",
    "2–3",
    "4–7",
    "8–15",
    "16–31",
    "32–63",
    "64–127",
    "128–1023",
    "≥1024",
)
INK, MUTED, LINE = "#102f43", "#4d6271", "#c5d2d8"
SCALE = LinearSegmentedColormap.from_list(
    "mass", ["#f6f9fa", "#e1f1ee", "#a1d6ce", "#3b9999", "#075164"]
)
NORM = LogNorm(0.05, 100, clip=True)


def masses(bins, n):
    values = [0] * len(ENDS)
    for row in bins:
        j = next(j for j, hi in enumerate(ENDS) if int(row["hi"]) <= hi)
        values[j] += int(row["count"])
    if sum(values) != n:
        raise ValueError("histogram total mismatch")
    return [100 * x / n for x in values]


def plot(folder):
    with (folder / "ulp_models.csv").open() as f:
        models = list(csv.DictReader(f))
    with (folder / "ulp_bins.csv").open() as f:
        bins = list(csv.DictReader(f))
    size = models[0]["size"]
    height = 3.8 + len(models)
    fig, ax = plt.subplots(figsize=(16, height * 0.405))
    fig.subplots_adjust(left=0.015, right=0.985, top=1, bottom=0)
    ax.set(xlim=(0, 19.75), ylim=(height, 0))
    ax.set_axis_off()

    def label(x, y, s, fs=10, bold=False, color=INK, align="center"):
        ax.text(
            x,
            y,
            s,
            color=color,
            fontsize=fs,
            ha=align,
            va="center",
            fontweight="bold" if bold else "normal",
        )

    label(
        0,
        0.68,
        f"Qwen3-{size}B    /    Absolute BF16 ULP distance",
        18,
        True,
        align="left",
    )
    label(0, 1.54, "Fine-tune", 11, True, align="left")
    label(
        3.15,
        1.54,
        "Share of linear weights in each distance bin (%)",
        11,
        True,
        align="left",
    )
    label(13.5, 1.54, "Distance (ULP)", 11, True, align="left")
    label(17.78, 1.54, "Rates (%)", 11, True, align="left")
    label(0, 2.21, "ID   /   Publisher", color=MUTED, align="left")
    for j, s in enumerate(LABELS):
        label(3.65 + j, 2.21, s, 8.7, color=MUTED)
    metrics = [
        (13.86, "P50", "abs_p50"),
        (14.78, "P90", "abs_p90"),
        (15.88, "P99", "abs_p99"),
        (17.02, "P99.9", "abs_p999"),
        (18.27, ">127", "gt127_pct"),
        (19.28, "Flip", "sign_flip_pct"),
    ]
    for x, title, _ in metrics:
        label(x, 2.21, title, color=MUTED)

    for i, r in enumerate(models):
        y = i + 3.16
        name, status = r["model"], r["status"]
        pooled = status == "pooled"
        if name == "original_valid":
            ax.axhline(y - 0.50, color=INK, lw=1.1)
        if pooled:
            who = (
                "Original" if name == "original_valid" else "With S11"
            ) + f"  ·  {r['models']} valid"
        else:
            who = name.upper() + "    " + r["repo"].split("/")[0]
            if status == "reserve_alt03":
                who += "  (reserve)"
        label(0, y, who, 10, pooled, align="left")
        if not int(r["finite"]):
            label(
                3.35,
                y,
                "All NaN in linear weights    /    excluded",
                color=MUTED,
                align="left",
            )
            continue
        values = masses([b for b in bins if b["model"] == name], int(r["finite"]))
        for j, v in enumerate(values):
            shade = NORM(max(v, 0.05))
            ax.add_patch(
                Rectangle((3.17 + j, y - 0.45), 0.96, 0.90, fc=SCALE(shade), ec="none")
            )
            label(
                3.65 + j,
                y,
                "<0.01" if 0 < v < 0.005 else f"{v:.2f}",
                9.5,
                pooled,
                "#ffffff" if shade > 0.83 else "#00080c",
            )
        for x, _, key in metrics:
            value = (
                f"{int(r[key]):,}" if key.startswith("abs") else f"{float(r[key]):.2f}"
            )
            label(x, y, value, 9.5, pooled)
    ax.axhline(height - 1.09, color=LINE, lw=0.8)
    label(
        0,
        height - 0.54,
        f"Relative to Qwen/Qwen3-{size}B    ·    Flip = sign bit changed    ·    Pooled by weight count    ·    Logarithmic color scale",
        9.5,
        color=MUTED,
        align="left",
    )
    fig.savefig(folder / "ulp.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    for folder in parser.parse_args().folders:
        plot(folder)
