"""Full checkpoint audit and independent round-trip billing on sgpu03."""

import csv
import ctypes as ct
import hashlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from survey_io import GROUPS, mat, tensors

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / "pair_delta"))
from grades import C4Plane, Grades, TierCodec  # noqa: E402

FIELDS = (
    "elements zero ulp_gt31 ulp_gt127 ulp_gt1023 sign exp_change xor_ge256 "
    "ulp_one ulp_one_xor_ge16 ulp_one_xor_ge128 ulp_gt127_xor_lt256 "
    "ulp_le127_xor_ge256 nonfinite ulp_gt127_sign ulp_gt127_same_sign"
).split()


class Split(TierCodec):
    name = "split"
    fields = (
        "pair_bits contexts anchor_bits table_bytes peak_patch peak_raw over32 over64 "
        "patch blocks slow side_start end raw flat odd over96 score"
    ).split()


def save(path, data):
    tmp = path.with_suffix(".part")
    with tmp.open("w") as out:
        wr = csv.DictWriter(out, fieldnames=list(data[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(data)
    tmp.replace(path)


def audit(name, ref, target, key):
    x, y = ref[key], target[key]
    if y.shape != x.shape:
        raise ValueError(key)
    a, b = x.reshape(-1), y.reshape(-1)
    different, nf = 0, 0
    for i in range(0, a.size, 2**21):
        aa, bb = a[i : i + 2**21], b[i : i + 2**21]
        different += int(np.count_nonzero(aa != bb))
        nf += int(np.count_nonzero((bb & 0x7F80) == 0x7F80))
    return dict(
        model=name,
        tensor=key,
        elements=x.size,
        changed=different,
        nonfinite=nf,
        sha256=hashlib.sha256(y).hexdigest(),
    )


def compare(name, out, lib, workers):
    out.mkdir(exist_ok=True)
    ref = tensors("base")
    target = tensors(name)
    native = ct.CDLL(str(lib.resolve()))
    args = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_void_p]
    native.measure.argtypes = args
    native.measure.restype = ct.c_int
    native.joint_counts.argtypes = args
    native.joint_counts.restype = None
    codecs = [(Split(lib), 0), (C4Plane(lib), -1), (Grades(lib), 0)]

    def evaluate(key):
        i, group = key
        a, b = mat(ref, i, group), mat(target, i, group)
        row = dict(model=name, layer=i, group=group, elements=a.size)
        sizes = np.zeros(3, np.uint64)
        if native.measure(a.ctypes.data, b.ctypes.data, a.size, sizes.ctypes.data):
            raise ValueError((name, key, "reference codec"))
        row.update(zip(("t2_rans", "t2_c4", "bitx_rans"), map(int, sizes)))
        hist = np.zeros((256, 16), np.uint64)
        native.joint_counts(a.ctypes.data, b.ctypes.data, a.size, hist.ctypes.data)
        if hist[255, 0] or hist[:, 13].sum() or hist[:, 0].sum() != a.size:
            raise ValueError((name, key, "nonfinite or missing counts"))
        for codec, param in codecs:
            stream, stats = codec.pack(a, b, param)
            if not np.array_equal(codec.unpack(a, stream), b):
                raise ValueError((name, key, codec.name))
            row[codec.name + "_bytes"] = stream.size
            row[codec.name + "_sha256"] = hashlib.sha256(stream).hexdigest()
            row.update({codec.name + "_" + field: int(z) for field, z in zip(codec.fields, stats)})
            del stream
        # The original encoder uses 256 consecutive words. c4plane_old
        # bills the same tiers on 16x16 tiles, with different byte rounding.
        if abs(row["t2_c4"] - row["c4plane_old"]) > 2 * row["c4plane_tiles"]:
            raise ValueError((name, key, "C4 padding or extended-count bound"))
        return row, hist

    start = time.monotonic()
    with ThreadPoolExecutor(workers) as ex:
        audit_rows = list(ex.map(lambda k: audit(name, ref, target, k), sorted(ref)))
        save(out / f"audit_{name}.csv", audit_rows)
        print(name, "audit", sum(r["changed"] > 0 for r in audit_rows), len(audit_rows), flush=True)
        records, totals = [], np.zeros((256, 16), np.uint64)
        for row, hist in ex.map(evaluate, [(i, g) for i in range(36) for g in GROUPS]):
            records.append(row)
            totals += hist
            if not len(records) % 24:
                print(name, len(records), round(time.monotonic() - start, 1), flush=True)
    if len(records) != 144 or totals[:, 0].sum() != 6945767424:
        raise ValueError("incomplete projections")
    save(
        out / f"exponents_{name}.csv",
        [
            dict(model=name, base_exponent=i, **dict(zip(FIELDS, map(int, r))))
            for i, r in enumerate(totals)
            if r[0]
        ],
    )
    save(out / f"layout_{name}.csv", records)
    for f in ("t2_c4", "t2_rans", "bitx_rans", "split_bytes", "c4plane_bytes", "grades_bytes"):
        print(name, f, round(sum(r[f] for r in records) * 8 / 6945767424, 6), flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ids", nargs="+")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--out", type=Path, default=Path("layout"))
    p.add_argument("--lib", type=Path, default=Path("layouts.so"))
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    from survey_io import ROOT

    deadline = time.monotonic() + 3 * 3600
    for name in a.ids:
        if a.wait and name != "test":
            while not all((ROOT / "ready" / f"{n}.json").is_file() for n in ("base", name)):
                if time.monotonic() > deadline:
                    raise TimeoutError(name)
                time.sleep(10)
        compare(name, a.out, a.lib, a.workers)
