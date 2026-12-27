"""CPU adapter for an optional single-table codec with explicit C fallback."""

from grades import TierCodec


class NoFit(ValueError):
    """A legal matrix exceeds the private table budget."""


def status(rc, _func, _args):
    if rc == 3:
        raise NoFit("No bounded single-table layout")
    if rc:
        raise ValueError(("single-table encoder", rc))
    return rc


class Flat(TierCodec):
    name = "abc"
    fields = (
        "width",
        "shorts",
        "raw",
        "max_raw",
        "max_short",
        "cap",
        "raw_limit",
        "common",
    )

    def __init__(self, library):
        super().__init__(library)
        self.encode.errcheck = status


def tag(stats):
    width, _, _, max_r, max_s, cap, raw, common = map(int, stats)
    if (
        width not in (8, 9)
        or cap not in (64, 96, 128)
        or raw not in (32, 64)
        or (width == 8 and (cap > 96 or raw > 32))
        or common + cap + raw != 1 << width
        or max_r > raw
        or max_s > cap
    ):
        raise ValueError(("invalid table", stats))
    return (10 if width == 9 else 0) + cap // 32 + (4 if raw == 64 else 0)
