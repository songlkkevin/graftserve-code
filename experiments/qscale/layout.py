"""Dense Qwen3 projection shapes, all sizes in BF16 elements."""

import numpy as np

GROUPS = {
    "qkv": ("q", "k", "v"),
    "o": ("o",),
    "gate_up": ("gate", "up"),
    "down": ("down",),
}
LAYERS = {14: 40, 32: 64}


def test_layers(size):
    return (0, LAYERS[size] // 2, LAYERS[size] - 1)


def shape(size, part):
    hidden = 5120
    q = {14: 5120, 32: 8192}[size]
    mlp = {14: 17408, 32: 25600}[size]
    return {
        "q": (q, hidden),
        "k": (1024, hidden),
        "v": (1024, hidden),
        "o": (hidden, q),
        "gate": (mlp, hidden),
        "up": (mlp, hidden),
        "down": (hidden, mlp),
    }[part]


def matrix(tensors, layer, group):
    a = [tensors[f"{layer}.{part}"] for part in GROUPS[group]]
    return a[0] if len(a) == 1 else np.concatenate(a, axis=0)


def specialization(stats):
    tag = int(stats[0])
    if stats[3] or stats[5]:
        return tag
    if stats[7] <= 64:
        return tag | 128
    if tag == 9 and stats[7] <= 96:
        return tag | 160
    return tag | 64
