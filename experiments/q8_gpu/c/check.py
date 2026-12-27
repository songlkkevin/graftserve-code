"""Simulate the fused packet's shared-memory accesses on complete bit patterns."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pair_delta"))
from grades import TierCodec


class Codec(TierCodec):
    name = "abc"
    fields = tuple(range(32))


def words(a):
    n, d = a.shape
    # Output axes are block row, block col, fragment, lane, pair.
    b = a.reshape(n // 16, 2, 8, d // 32, 2, 2, 4, 2)
    return b.transpose(0, 3, 4, 2, 6, 5, 1, 7).copy().view("u4").reshape(-1, 2, 32, 4)


def check(stream, root, target):
    a = words(root)
    b = words(target)
    blocks = len(a)
    s = int(stream.view("u4")[3])
    body = 128 + 16 * s
    stop = body + 256 * blocks
    lut = stream[128:body].view("u4")
    ids = stream[body:stop].reshape(a.shape).astype("u4")
    if s == 256:
        extra = stream[stop : stop + 32 * blocks].reshape(blocks, 1, 32, 1).astype("u4")
        stop += 32 * blocks
        ids |= ((extra >> np.arange(8, dtype="u4").reshape(1, 2, 1, 4)) & 1) << 8
    head = stream[stop : stop + 4 * blocks].view("u4")
    dense = (head >> 31) != 0
    headers = head & 0x3FFFFFFF
    rawstart = 96 if s == 128 else 128
    rawaddr = headers[:, None] + np.arange(256)
    table = np.empty((blocks, 256), dtype="u4")
    table[dense] = stream.view("u4")[rawaddr[dense]]
    off = 2 * headers[:, None] - rawstart + np.arange(rawstart)
    x = stream.view("u2")[off[~dense]].astype("u4")
    table[~dense, :rawstart] = (x & 255) + ((x >> 8) << 16) - 0x800080
    table[~dense, rawstart : rawstart + 32] = stream.view("u4")[rawaddr[~dense, :32]]
    if s == 256:
        spill = (head & 0x40000000) != 0
        table[spill, 160:] = stream.view("u4")[rawaddr[spill, 32:128]]
    private = (ids < s) | dense[:, None, None, None]
    context = (
        ((a << 1) & 1024) | ((a >> 14) & 2048)
        if s == 256
        else (a & 512) | ((a >> 15) & 1024)
    )
    private_val = table[np.arange(blocks)[:, None, None, None], ids & 255]
    fixed_val = lut[(context >> 2) + (ids & (s - 1))]
    np.testing.assert_array_equal(a + np.where(private, private_val, fixed_val), b)


def main():
    codec = Codec(sys.argv[1])
    rng = np.random.default_rng(76347)
    counters = np.zeros(7, dtype="u8")
    for width in (0, 8, 9):
        base = np.arange(65536, dtype="u2")
        rng.shuffle(base)
        base = base.reshape(256, 256)
        tests = [base, ~base, rng.integers(65536, size=base.shape, dtype="u2")]
        for cap in (4, 7, 8, 10, 15, 25, 50, 100, 200, 500, 4096):
            tests.append(
                base + rng.integers(-cap, cap, size=base.shape, dtype="i2").view("u2")
            )
        for t in tests:
            st, counts = codec.pack(base, t, width)
            np.testing.assert_array_equal(codec.unpack(base, st), t)
            check(st, base, t)
            counters += counts[:7]
    assert np.all(counters > 0)
    print(
        "42 packet tests passed on all 65536 BF16 base bit patterns", counters.tolist()
    )


if __name__ == "__main__":
    main()
