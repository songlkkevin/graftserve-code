"""Confirm the sanitizer traces exercise the exact timed binary and all target branches."""

import argparse
import csv
import hashlib
import re
from pathlib import Path

from report_checks import CASES
from subset_plan import reference


def validate(folder, timed):
    sha = (folder / "sha256").read_bytes()
    if sha != (timed / "sha256").read_bytes():
        raise ValueError("Wrong build")
    (binary,) = re.findall(
        r"^([a-f0-9]{64})  (?:[^ ]*/)?gpu\.so$", sha.decode(), re.MULTILINE
    )
    hashes = (folder / "probes.sha").read_text()
    extended = "probe_repairs.py" in hashes
    if (folder / "flags.txt").read_bytes() != (timed / "flags.txt").read_bytes():
        raise ValueError("Test and timing flags differ")
    if extended != ("-DGS_MAPPED_EXTRA=" in (folder / "flags.txt").read_text()):
        raise ValueError("Probe does not match encoder")
    banks = (
        {3: (208, 209, 213, 215), 4: (213, 211, 215, 208), 5: (215, 9, 208, 213)}
        if extended
        else {0: (208, 209, 211, 209), 1: (208, 209, 211, 9), 2: (208, 209, 9, 9)}
    )
    for line in hashes.splitlines():
        digest, path = line.split()
        source = (
            Path(__file__).resolve().parents[1]
            / Path(path).parent.name
            / Path(path).name
        )
        if digest != hashlib.sha256(source.read_bytes()).hexdigest():
            raise ValueError(("Probe source mismatch", source))
    groups = {
        (shape, mode, mixed)
        for shape, modes in CASES.items()
        for mode in modes
        for mixed in banks
    }
    cases = ("041", "0431", "04213", "42", "314", "4312", "043", "43")
    expected = {
        (s, m, z, c, h) for s, m, z in groups for c in cases for h in (1, 2, 4, 8)
    }
    for tool in ("memcheck", "synccheck"):
        lines = (folder / f"{tool}.log").read_text().splitlines()
        if lines[0] != "========= COMPUTE-SANITIZER" or lines[-2:] != [
            "OK",
            "========= ERROR SUMMARY: 0 errors",
        ]:
            raise ValueError(("Incomplete boundary checks", tool))
        left = expected.copy()
        sets = groups.copy()
        shape = None
        for line in lines[1:-2]:
            if line.startswith("PACK "):
                n, d, m, z, a, b, c, e, root, *deltas = map(int, line.split()[1:])
                shape = n, d
                codes = (0, a, b, c, e)
                desired = (0, *banks.get(z, ()))
                if (
                    (shape, m, z) not in sets
                    or codes != desired
                    or len(deltas) != 4
                    or not (
                        n * d * 3 // 2 < root < 2 * n * d and min(deltas) > n * d // 2
                    )
                ):
                    raise ValueError(("Unexpected bank", line))
                sets.remove((shape, m, z))
                continue
            match = re.fullmatch(
                r"CHECK ([0-4]+) (\d+) 0 \[(\d+), (\d+), (\d+)\]", line
            )
            if not match or not shape:
                raise ValueError(line)
            ids = match[1]
            h, parts, kind, smem = map(int, match.groups()[1:])
            key = shape, m, z, ids, h
            stream = tuple(codes[int(i)] for i in ids if i != "0")
            plan = reference(
                shape, m, int("0" in ids), len(stream), h, context_c=True, codes=stream
            )
            if key not in left or plan != [parts, kind, smem]:
                raise ValueError(("unexpected check", key, plan, line))
            left.remove(key)
            yield (
                tool,
                n,
                d,
                m,
                z,
                ids,
                h,
                parts,
                kind,
                smem,
                root,
                sum(deltas),
                0,
                binary,
            )
        if left or sets:
            raise ValueError(("Missing cases", tool, left, sets))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "timed", "out"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    rows = list(validate(args.folder, args.timed))
    with args.out.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            "tool n d mode mixed ids rows split kind shared base_bytes delta_bytes errors binary".split()
        )
        writer.writerows(rows)
    print(len(rows), "checks verified")


if __name__ == "__main__":
    main()
