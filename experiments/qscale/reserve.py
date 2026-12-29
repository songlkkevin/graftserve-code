"""One separately identified 32B reserve after detecting a NaN-only checkpoint."""

import json

from scan import checkpoint, release, survey, tensors, validate
from stream import BASE, CACHE, ROOT, log


def main():
    size = 32
    name = "s11"
    folder = ROOT / "32"
    models = json.loads((folder / "models.json").read_text())
    m = next(
        x
        for x in json.loads((folder / "alternates.json").read_text())
        if x["id"] == "alt03"
    )
    if not m["outside_frame"] or m["repo"].split("/")[0] in [
        x["repo"].split("/")[0] for x in models
    ]:
        raise ValueError("unexpected reserve")
    csv = folder / "s11.csv"
    if not csv.exists():
        base = tensors(size, checkpoint(size, "base", *BASE[size]))
        path = checkpoint(size, name, m["repo"], m["revision"])
        survey(size, name, base, tensors(size, path), csv)
    validate(size, name, csv)
    record = json.loads((folder / "s11.json").read_text())
    if any(record[k] != m[k] for k in ("repo", "revision", "shards")):
        raise ValueError("unexpected reserve data")
    if (CACHE / "32" / name).exists():
        release(size, name)
    log("COMPLETE", size, name)


if __name__ == "__main__":
    main()
