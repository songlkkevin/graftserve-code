"""Draw the survey's per-layer scientific figure from the small result tables."""

import argparse
import xml.etree.ElementTree as ET
from bisect import bisect_right
from html import escape
from pathlib import Path

from report import read

LABELS = [
    "FormalMath",
    "TradingAgentRL",
    "Debug unlearn",
    "MCP SFT",
    "Mixed agent",
    "Movie SFT",
    "SERA 3160",
    "StackExchange",
    "Shiyelnts",
    "Bash traces",
]
DISTANCE = (0.5, 1, 2, 4, 8, 16)
RATES = (4, 5, 6, 6.5, 8, 10)
PANELS = [
    (
        "gt127_pct",
        "Absolute ULP distance above 127",
        "% of weights",
        DISTANCE,
        ["#e7f1f5", "#badde3", "#7cbbce", "#4b88b0", "#4d5f91", "#4d356b", "#271338"],
    ),
    (
        "fixed_bpw",
        "Fixed8 → Wide9 → U8S",
        "bits per weight",
        RATES,
        ["#00555a", "#0c817c", "#65b7ae", "#b9ded0", "#f6cd84", "#df8747", "#a23a31"],
    ),
    (
        "t2_prefix_bpw",
        "Ordered ULP with exponent-conditioned suffixes",
        "bits per weight",
        RATES,
        ["#00555a", "#0c817c", "#65b7ae", "#b9ded0", "#f6cd84", "#df8747", "#a23a31"],
    ),
]
INK = "#132f44"
MUTED = "#455f77"


def plot(src):
    stats = read(src / "summary.csv")
    data = {(r["model"], int(r["layer"])): r for r in read(src / "layers.csv")}
    w = 1170
    step = 22
    first = 208
    stride = 116 + step * len(stats)
    h = stride * 3 + 137
    doc = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        "<title>Qwen3-8B linear weights. Outlier frequency and two lossless encodings by layer.</title>",
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        '<g font-family="DejaVu Sans,Arial,sans-serif">',
    ]

    def label(x, y, text, size=13, color=INK, bold=400, align="start"):
        doc.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}" '
            f'font-weight="{bold}" fill="{color}">{escape(str(text))}</text>'
        )

    def rect(x, y, width, height, color, t=""):
        title = f"<title>{escape(t)}</title>" if t else ""
        doc.append(
            f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="2" fill="{color}">{title}</rect>'
        )

    label(27, 38, "Qwen3-8B   /   Outliers and lossless delta size by layer", 25, bold=700)
    label(
        28,
        64,
        f"{len(stats)} full fine-tunes   ·   36 layers each   ·   QKV, O, Gate/Up and Down weighted by element count",
        15,
        MUTED,
    )
    for k, (key, heading, unit, bins, colors) in enumerate(PANELS):
        y = 86 + stride * k
        rect(16, y, w - 32, stride - 14, "white")
        label(29, y + 31, heading, 17, INK, 700)
        label(29, y + 55, unit, 12, MUTED)
        for j, col in enumerate(colors):
            x = 632 + j * 73
            rect(x, y + 13, 71, 12, col)
            a, b = (bins[j - 1] if j else 0), (bins[j] if j < len(bins) else None)
            span = f"{a:g}–{b:g}" if b else f"≥{a:g}"
            label(x + 35, y + 40, span, 11, MUTED, align="middle")
        label(29, y + 77, "Sample", 12, MUTED, 700)
        for i in range(36):
            label(first + i * step + 10, y + 77, i, 11, MUTED, align="middle")
        label(1050, y + 77, "Mean", 12, MUTED, 700, "end")
        label(1138, y + 77, "Peak", 12, MUTED, 700, "end")
        for j, r in enumerate(stats):
            name = r["model"]
            z = y + 84 + step * j
            label(29, z + 15, name.upper(), 12, MUTED)
            label(67, z + 15, LABELS[int(name[1:]) - 1], 13)
            values = [float(data[name, i][key]) for i in range(36)]
            assert abs(sum(values) / 36 - float(r[key])) < 1e-6
            for i, v in enumerate(values):
                rect(
                    first + i * step,
                    z,
                    20,
                    20,
                    colors[bisect_right(bins, v)],
                    f"{name.upper()} / layer {i} / {v:.3f} {unit}",
                )
            label(1050, z + 15, f"{float(r[key]):.2f}", 13, INK, 700, "end")
            label(1138, z + 15, f"{max(values):.2f}", 13, INK, 400, "end")
    label(
        28,
        h - 26,
        "Warmer cells in the two lower panels mark layers at or above 6.5 bpw. Shared reference bytes are excluded.",
        13,
        MUTED,
    )
    doc.append("</g></svg>")
    image = "\n".join(doc) + "\n"
    ET.fromstring(image)
    (src / "layers.svg").write_text(image)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", nargs="?", type=Path, default=Path("out"))
    plot(parser.parse_args().directory)
