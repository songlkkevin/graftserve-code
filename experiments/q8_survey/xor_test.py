"""Independent NumPy reference for xor.cpp, including C4 byte rounding."""
import numpy as np

from xor_scan import load_scanner, measure


def blocks(x, cols=16):
    n, d = x.shape
    return x.reshape(n // 16, 16, d // cols, cols).transpose(0, 2, 1, 3).reshape(-1, 16 * cols)


def remap(a, x, tables):
    if not tables:
        return x
    ctx = np.clip((a >> 7) & 255, 110, 125) - 110 if tables == 16 else np.zeros_like(a)
    z = np.empty_like(x)
    for c in range(tables):
        here = ctx == c
        values = x[here]
        if not len(values):
            continue
        top = np.argsort(-np.bincount(values, minlength=65536), kind="stable")[:272]
        rank = np.full(65536, 272)
        rank[top] = np.arange(272)
        z[here] = rank[values]
        ordinary = z[here] < 272
        np.testing.assert_array_equal(top[z[here][ordinary]], values[ordinary])
    return z


def reference(a, b):
    x = a ^ b
    events = [(x & 0x8000) > 0, (x & 0x7f80) > 0, x >= 256]
    coding = []
    for tables in (0, 1, 16):
        z = blocks(remap(a, x, tables))
        plans = []
        for u, v in ((0, 4), (0, 8), (2, 6), (4, 8)):
            raw = z >= (1 << u) + (1 << v)
            payload = np.where(raw, 0, np.where(z < (1 << u), u, v))
            plans.append((payload.sum() + 24 * raw.sum(), u, v, payload, raw))
        _, u, v, payload, raw = min(plans, key=lambda p: p[0])
        # Build representative component lengths independently, using np.packbits
        # on a dummy stream of the actual bit count for each normal payload.
        size = 16 + 544 * tables + 4 * (len(z) + 1)
        for bits, count in zip(payload.sum(axis=1), raw.sum(axis=1)):
            size += 32 + (2 if count >= 255 else 1) + 3 * count
            size += np.packbits(np.zeros(bits, np.uint8)).nbytes
        coding.append((u, v, size))
        events.append(raw.reshape(-1, a.shape[1] // 16, 16, 16).transpose(0, 2, 1, 3).reshape(a.shape))
    tiles = [[np.bincount(blocks(e, cols).sum(axis=1), minlength=513)
              for e in events] for cols in (16, 32)]
    return np.bincount(x.ravel(), minlength=65536), tiles, coding


def main():
    scanner = load_scanner()
    rng = np.random.default_rng(12)
    a = rng.integers(0, 65536, size=(32, 64), dtype=np.uint16)
    special = np.zeros_like(a)
    special[:16, :32] = 65535
    special[0, 0] = 0   # adjacent tiles with 255 and 256 raw entries
    cases = [np.zeros_like(a), special, np.arange(a.size, dtype=np.uint16).reshape(a.shape)]
    for limit in (17, 68, 257, 272, 65536):
        cases.append(rng.integers(0, limit, size=a.shape, dtype=np.uint16))
    cases.append(rng.choice([0, 1, 2, 3, 67], a.shape).astype(np.uint16))
    cases.append(rng.choice([0, 0, 0, 0, 1, 255], a.shape).astype(np.uint16))
    modes = set()
    for x in cases:
        b = a ^ x
        result = measure(scanner, a, b)
        for actual, expected in zip(result, reference(a, b)):
            np.testing.assert_array_equal(actual, expected)
        modes.add(tuple(result[2][0, :2]))
    assert modes == {(0, 4), (0, 8), (2, 6), (4, 8)}, modes
    print(f"{len(cases)} cases, all profiles, all histograms and byte counts matched")


if __name__ == "__main__":
    main()
