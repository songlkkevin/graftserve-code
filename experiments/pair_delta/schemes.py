"""Matrix-level policies shared by the H20 runner and the byte-count audit."""

from base import BASES

PROJECTIONS = ("qkv", "o", "gate_up", "down")
# The root storage for each projection is independent of the requested variant,
# token counts and matrix-level delta fallback.
ROOTS = {
    **{b: (b,) * 4 for b in BASES},
    "balanced": ("direct12", "bf16", "mixed14", "direct12"),
    "linear": ("direct12", "direct12", "mixed14", "direct12"),
    "mlp": ("direct12", "direct12", "mixed14", "mixed14"),
    "llm": ("direct12", "bf16", "mixed14", "mixed14"),
}
FORMATS = {
    "original": [("pair8", 16), ("wide9", 24), ("u8s", 0)],
    "compact": [("pair8", 0), ("wide9", 24), ("u8s", 0)],
    "fixed": [("fixed8", 0), ("wide9", 24), ("u8s", 0)],
    "wide": [("wide9", 0), ("u8s", 0)],
    "literal": [("u8s", 0)],
    "adaptive": "adaptive",
    "bridge": "bridge",
    "pairs": "pairs",
    "window": "window",
    "pairs_ctx": "pairs_ctx",
    "sparse8": "sparse8",
    "c4plane": "c4plane",
    "palette_auto": "palette_auto",
    "palette": "palette",
    "palette_ctx": "palette_ctx",
    "palette_window": "palette_window",
    "grid4": "grid4",
    "grid16": "grid16",
}
# Tie order is shared by offline packing and independent size auditing.
AUTO_TABLES = ("palette", "palette_ctx", "sparse8")
POLICIES = {
    **{p: (p,) * 4 for p in FORMATS},
    # In the two projection-specific controls, only one MLP projection
    # uses fixed-address shorts. The other MLP projection uses compact shorts.
    "short": ("compact", "literal", "compact", "fixed"),
    "long": ("compact", "literal", "fixed", "compact"),
}
BYTE_FIELDS = {
    ("pair8", 16): "pair8_bytes",
    ("pair8", 0): "pair8_0_bytes",
    ("fixed8", 0): "fixed8_bytes",
    ("wide9", 24): "wide9_bytes",
    ("wide9", 0): "wide9_0_bytes",
    ("u8s", 0): "u8s_padded_bytes",
}


def resolve(base_policy, policy, group):
    i = PROJECTIONS.index(group)
    return ROOTS[base_policy][i], FORMATS[POLICIES[policy][i]]


def selected(policy, group, detail):
    """Predict the first valid stream from independently packed all-layer sizes."""
    p = POLICIES[policy][PROJECTIONS.index(group)]
    formats = FORMATS[p]
    if formats == "palette_auto":
        formats = min(AUTO_TABLES, key=lambda name: detail[name + "_bytes"])
    if isinstance(formats, str):
        return formats, 0, detail[formats + "_bytes"]
    for f, copies in formats:
        size = detail[BYTE_FIELDS[f, copies]]
        if size:
            return f, copies, size
    raise ValueError(("Missing fallback", policy, group))
