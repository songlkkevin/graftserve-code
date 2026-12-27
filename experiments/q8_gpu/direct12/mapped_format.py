"""Descriptors for single-table C. Odd tags use the 9-bit ID stream."""

# (ID bits, signed pair capacity, full pair capacity) -> model.offset
CODES = {
    (8, 64, 32): 208,
    (9, 64, 32): 209,
    (9, 96, 32): 211,
    (9, 128, 64): 213,
    (9, 160, 96): 215,
}


def mapped_code(stats):
    width, ns, nr, mr, ms, cap, raw, common = map(int, stats)
    code = CODES.get((width, cap, raw))
    if (
        not code
        or common != (1 << width) - cap - raw
        or not 0 <= mr <= min(raw, nr)
        or not 0 <= ms <= min(cap, ns)
    ):
        raise ValueError(("invalid mapped C format", stats))
    return code
