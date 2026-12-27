"""Convert q8_survey verified tensor offsets and hashes into range requests."""

import csv
import json
from pathlib import Path

from survey_io import ROOT, tensors

from samples import SAMPLES


def index():
    records = {}
    for name in SAMPLES:
        spec = json.loads((ROOT / "ready" / f"{name}.json").read_text())
        with (ROOT / "layout" / f"audit_{name}.csv").open() as src:
            audit = {r["tensor"]: r for r in csv.DictReader(src)}
        items = {}
        for key, t in tensors(name).items():
            if not key.endswith("_proj.weight") or int(key.split(".")[2]) not in (
                0,
                18,
                35,
            ):
                continue
            base = t
            while getattr(base.base, "filename", None):
                base = base.base
            short = key.split(".")[2] + "." + key.split(".")[-2][:-5]
            items[short] = [
                Path(base.filename).name,
                base.offset + t.ctypes.data - base.ctypes.data,
                t.shape,
                audit[key]["sha256"],
            ]
        assert (
            len(items) == 21
            and sum(x[2][0] * x[2][1] for x in items.values()) == 578813952
        )
        records[name] = [spec["repo"], spec["revision"], items]
    print(json.dumps(records, separators=(",", ":")))


if __name__ == "__main__":
    index()
