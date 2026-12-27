"""Lossless BF16 codecs for graded extensions and exponent-conditioned prefix lookups."""

import ctypes as ct
from pathlib import Path

import numpy as np
from delta import check


class TierCodec:
    name = ""
    fields = ()

    def __init__(self, library):
        self.lib = lib = ct.CDLL(str(Path(library).resolve()))
        ptr, integer, size = ct.c_void_p, ct.c_int, ct.c_size_t
        self.encode = getattr(lib, "encode_" + self.name)
        self.decode = getattr(lib, "decode_" + self.name)
        self.free = getattr(lib, "free_" + self.name)
        self.encode.argtypes = [
            ptr,
            ptr,
            integer,
            integer,
            integer,
            ptr,
            ct.POINTER(ptr),
            ct.POINTER(size),
        ]
        self.decode.argtypes = [ptr, ptr, size, ptr, integer, integer]
        self.free.argtypes = [ptr]
        self.free.restype = None

    def pack(self, a, b, width=0):
        check(a)
        check(b)
        if a.shape != b.shape:
            raise ValueError("Incompatible shapes")
        stats = np.zeros(len(self.fields), dtype=np.uint64)
        ptr, length = ct.c_void_p(), ct.c_size_t()
        if self.encode(
            a.ctypes.data,
            b.ctypes.data,
            *a.shape,
            width,
            stats.ctypes.data,
            ct.byref(ptr),
            ct.byref(length),
        ):
            raise ValueError("Cannot pack graded difference")
        try:
            stream = np.ctypeslib.as_array(
                (ct.c_uint8 * length.value).from_address(ptr.value)
            ).copy()
            return stream, stats
        finally:
            self.free(ptr)

    def unpack(self, a, stream):
        check(a)
        if (
            not isinstance(stream, np.ndarray)
            or stream.dtype != np.uint8
            or stream.ndim != 1
            or not stream.flags.c_contiguous
        ):
            raise ValueError("Expected a contiguous graded stream")
        result = np.empty_like(a)
        if self.decode(
            a.ctypes.data, stream.ctypes.data, stream.size, result.ctypes.data, *a.shape
        ):
            raise ValueError("Invalid graded stream")
        return result


class Grades(TierCodec):
    name = "grades"
    fields = (
        "width",
        "mid",
        "wide",
        "extra4",
        "extra8",
        "extra16",
        "max_side_bits",
        "negative_literals",
        "side_start",
        "end",
    )


class Bridge(TierCodec):
    """Store one byte offset between two adjacent MMA packets per lane."""

    name = "bridge"
    fields = (
        "width",
        "wide",
        "extra8",
        "extra16",
        "peak_span",
        "max_lane",
        "max_fragment",
        "negative_literals",
        "gt8",
        "gt16",
        "over512",
        "side_start",
        "end",
    )


class PairLut(TierCodec):
    """Two BF16 differences per 32-bit descriptor, with an optional base context."""

    name = "pair_lut"
    defaults = ("pairs", "pairs_ctx")
    palette = ("palette", "palette_ctx", "palette_window")
    windows = ("window", "palette_window")
    profiles = (*defaults, "window", *palette)
    fields = (
        "pair_bits",
        "contexts",
        "anchor_bits",
        "table_bytes",
        "peak_span",
        "max_lane",
        "max_fragment",
        "over512",
        "gt8",
        "gt16",
        "slow",
        "side_start",
        "end",
        "len0",
        "len1",
        "len2",
        "len3",
        "len4",
    )

    def pack(self, a, b, profile="pairs", *, bits=0):
        mode = 64 if profile in self.palette else 0
        if profile in self.windows:
            if bits:
                raise ValueError("Window policy selects the width")
            return super().pack(a, b, mode | 32)
        if profile not in self.profiles or bits not in (
            0,
            *range(4, 11 if profile.endswith("_ctx") else 13),
        ):
            raise ValueError("Invalid pair dictionary profile or primary width")
        return super().pack(a, b, mode | bits | (int(profile.endswith("_ctx")) << 4))


class C4Plane(TierCodec):
    """C4 tiers in MMA order, with a fixed low field and a compact extension."""

    name = "c4plane"
    profiles = ("c4plane",)
    fields = ("mode low_bits high_bits tiles extra raw peak_hi peak_raw pad odd "
              "slow side_start end old").split()

    def pack(self, a, b, profile="c4plane"):
        if profile == "c4plane":
            profile = -1
        if profile not in (-1, 0, 1, 2, 3):
            raise ValueError("Invalid C4 profile")
        return super().pack(a, b, profile)


class Sparse8(TierCodec):
    """Bit masks for unchanged pairs and byte indices for the others."""

    name = "sparse8"
    profiles = ("sparse8",)
    fields = (
        "pair_bits",
        "contexts",
        "anchor_bits",
        "table_bytes",
        "peak_span",
        "max_lane",
        "max_nonzero",
        "over512",
        "nonzero",
        "over4_keys",
        "slow",
        "side_start",
        "end",
        "len0",
        "len1",
        "len2",
        "len3",
        "len4",
    )

    def pack(self, a, b, profile="sparse8"):
        if profile not in self.profiles:
            raise ValueError("Expected sparse8 profile")
        return super().pack(a, b, 8)


class Grid(TierCodec):
    """Rectangular bins with two-component fields counted in four-bit units."""

    name = "grid"
    profiles = ("grid4", "grid16")
    fields = PairLut.fields + ("len5", "len6", "len7", "len8")

    def pack(self, a, b, profile="grid4", *, bits=0):
        if profile not in self.profiles or bits not in (
            0,
            *range(3, 9 if profile == "grid16" else 10),
        ):
            raise ValueError("Invalid exponent groups or primary width")
        return super().pack(a, b, bits | (int(profile == "grid16") << 4))


class Prefix(TierCodec):
    """One table lookup and up to 16 extra bits for each weight."""

    name = "prefix"
    fields = (
        "width",
        "span",
        "bit_count",
        "lut_size",
        "index_size",
        "literals",
        "max_lane",
        "max_block",
        "raw",
        "fold",
        "absolute",
        "xor",
        "overflow",
        "end",
        "max_half",
        "over32",
        "over48",
        "over64",
        "highbytes",
    )
    profiles = ("direct-6-64", "direct-8-256", "direct-9-1024", "center-6-8", "center-8-256")

    def pack(self, a, b, profile="center-8-256"):
        layout, width, span = profile.split("-")
        w, s = int(width), int(span)
        if layout not in ("direct", "center") or not (4 <= w <= 9 and 4 <= s <= 1024):
            raise ValueError("Invalid prefix profile")
        control = w | (s << 4) | (int(layout == "center") << 16)
        return super().pack(a, b, control)


def test(lib):
    codec = Grades(lib)
    rng = np.random.default_rng(817)
    for shape in ((16, 32), (32, 64), (128, 512), (256, 512)):
        a = np.resize(np.arange(65536, dtype=np.uint16), shape)
        for b in (
            a,
            a ^ np.uint16(32768),
            a + rng.integers(-5, 6, shape, dtype=np.int16).view(np.uint16),
            a + rng.integers(-350, 351, shape, dtype=np.int16).view(np.uint16),
            rng.integers(65536, size=shape, dtype=np.uint16),
        ):
            for w in (0, 2, 3, 4, 5, 6):
                buf, stats = codec.pack(a, b, w)
                assert not w or w == stats[0]
                assert len(buf) % 128 == 0
                assert stats[9] + 4 <= len(buf) < stats[9] + 132
                np.testing.assert_array_equal(codec.unpack(a, buf), b)
                damaged = buf.copy()
                damaged[12:16] = 255
                corrupt = buf.copy()
                # Packet zero must start at side offset zero, even when it
                # has no extensions. Keep the remaining bytes unchanged.
                corrupt[(128 + a.size * int(stats[0]) // 8 + 127) // 128 * 128] = 1
                for bad in (buf[:-1], damaged, corrupt):
                    try:
                        codec.unpack(a, bad)
                    except ValueError:
                        pass
                    else:
                        raise AssertionError("Accepted bad stream")
    print("Passed graded round trips")


if __name__ == "__main__":
    import sys

    test(sys.argv[1])
