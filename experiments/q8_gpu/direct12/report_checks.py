"""Verify per-mode Direct12 sanitizer coverage and the timed binary identity."""

import argparse
import csv
import re
from pathlib import Path

CASES = {
    (6144, 4096): (0, 1),
    (4096, 4096): (0,),
    (24576, 4096): (0, 1, 2),
    (4096, 12288): (0, 1),
}


def report(folder, timed, compact=False):
    manifest = (folder / "sha256").read_bytes()
    if manifest != (timed / "sha256").read_bytes():
        raise ValueError("Test and timing builds differ")
    (binary,) = re.findall(
        r"^([0-9a-f]{64})  (?:[^ ]*/)?gpu\.so$", manifest.decode(), re.MULTILINE
    )
    for tool in ("memcheck", "synccheck"):
        log = (folder / (tool + ".log")).read_text().splitlines()
        if log[:1] != ["========= COMPUTE-SANITIZER"] or log[-2:] != [
            "OK",
            "========= ERROR SUMMARY: 0 errors",
        ]:
            raise ValueError(("Missing or failed sanitizer check", tool))
        seen = set()
        for line in log[1:-2]:
            header = re.fullmatch(r"PACK \((\d+), (\d+)\) (\d+) (\d+) (\d+)", line)
            if header:
                n, d, mode, base, delta = map(int, header.groups())
                if compact:
                    if mode not in (16, 17, 18, 20, 21):
                        raise ValueError("Bad compact mode")
                    minimum = n * d * (8 + int(mode >= 20)) // 16 + 128
                else:
                    minimum = n * d + 128
                if not (n * d * 3 // 2 < base < 2 * n * d and delta >= minimum):
                    raise ValueError("Inconsistent stream sizes")
                continue
            m = re.fullmatch(r"CHECK 01 (\d+) (\d+) \[(\d+), (\d+), (\d+)\]", line)
            if not m:
                raise ValueError(line)
            h, tag, split, scratch, smem = map(int, m.groups())
            key = n, d, mode, h
            if (
                key in seen
                or tag != mode + (0 if compact else 8)
                or scratch != (2 if d == 12288 else 0)
                or (
                    compact
                    and split
                    != (6 if d == 12288 else 1 if n == 24576 and mode != 18 else 4)
                )
                or not 0 < smem <= 227 * 1024
                or split < 1
            ):
                raise ValueError((tool, key))
            seen.add(key)
            yield [tool, n, d, mode, h, split, scratch, smem, base, delta, 0, binary]
        if seen != {
            (n, d, c + kind, h)
            for (n, d), modes in CASES.items()
            for c in modes
            for kind in ((16,) if compact and c == 2 else (16, 20) if compact else (0,))
            for h in (1, 2, 4, 8)
        }:
            raise ValueError(("Incomplete coverage", tool))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("timed", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--compact", action="store_true")
    args = p.parse_args()
    data = list(report(args.folder, args.timed, args.compact))
    with args.output.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["tool", "n", "d", "mode", "height", "split", "scratch", "smem", "base_bytes", "delta_bytes", "errors", "gpu_sha256"]
        )
        w.writerows(data)
    print(len(data), "verified")
