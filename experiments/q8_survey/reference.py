"""Independent comparison with Qwen3-8B-Base and BF16 distances in real numbers."""

import csv
import ctypes as ct
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from fetch8 import verify
from survey_io import GROUPS, OLD, ROOT, load, mat, tensors

BUCKETS = ("zero", "same_1_7", "same_8_31", "same_32_127", "same_128_1023", "same_gt1023", "flip")
FIELDS = (
    "elements abs_qwen sum_abs_delta sum_sq_delta sum_abs_to_pretrained sum_sq_to_pretrained "
    "closer_qwen closer_pretrained equal_pretrained sum_sq_qwen"
).split()


def main():
    compare = ct.CDLL(str(ROOT / "reference.so")).reference_check
    compare.restype = None
    compare.argtypes = [ct.c_void_p] * 3 + [ct.c_size_t, ct.c_void_p]
    manifest = ROOT / "pretrained.json"
    if not manifest.exists():
        entry = json.loads((OLD / "qwen3-primary-manifest.json").read_text())["qwen3-base"]
        manifest.write_text(json.dumps(entry, indent=2) + "\n")
    entry = json.loads(manifest.read_text())
    assert entry["repo"] == "Qwen/Qwen3-8B-Base"
    verify(OLD / "qwen3-base", entry)
    alt = load(OLD / "qwen3-base", entry["shards"])
    ref = tensors("base")
    deadline = time.monotonic() + 3 * 3600
    keys = [(i, g) for i in range(36) for g in GROUPS]
    for m in range(1, 11):
        name = f"s{m:02d}"
        while not (ROOT / "ready" / f"{name}.json").is_file():
            if time.monotonic() > deadline:
                raise TimeoutError(name)
            time.sleep(10)
        target = tensors(name)

        def run(key):
            a, b, c = (mat(data, *key) for data in (ref, target, alt))
            r = np.zeros((len(BUCKETS), len(FIELDS)), np.float64)
            compare(a.ctypes.data, b.ctypes.data, c.ctypes.data, a.size, r.ctypes.data)
            assert np.isfinite(r).all() and r[:, 0].sum() == a.size
            return r

        with ThreadPoolExecutor(6) as pool:
            values = np.stack(list(pool.map(run, keys))).sum(axis=0)
        n = values.sum(axis=0)
        assert n[0] == 6945767424
        print(
            name,
            "RMS to Qwen3-8B / to Qwen3-8B-Base",
            np.sqrt(n[3] / n[0]),
            np.sqrt(n[5] / n[0]),
            "flip count vs squared error shares",
            values[6, 0] / n[0],
            values[6, 3] / n[3],
            flush=True,
        )
        with open(ROOT / f"layout/reference_{name}.csv", "w") as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(["model", "bucket", *FIELDS])
            for bucket, stats in zip(BUCKETS, values):
                out.writerow([name, bucket, *stats])


if __name__ == "__main__":
    main()
