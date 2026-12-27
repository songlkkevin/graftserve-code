"""Validate the Direct12 multi-variant loader on survey data with no GPU.

Use the real packers. The only stand-in is the final host-to-device copy.
Compare every resident byte with an independent CPU audit. A query changes
input/output descriptors only. It has no access to the offline encoders.
"""

import argparse
import csv
import ctypes as ct
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from bank_multi import Bank
from bench_multi import requests
from codec.packing import Packer
from common.abi import INT, PTR, Problem
from grades import TierCodec
from layout import specialization
from subset_bytes import COHORTS
from subset_plan import reference
from survey_io import GROUPS, mat, tensors
from test_multi import Tensor


class ContextC(TierCodec):
    name = "abc"
    fields = tuple(range(32))


class Storage(Tensor):
    """Expose the original CPU arrays with unique simulated device addresses."""

    def __init__(self, data):
        super().__init__(data.shape, 1)
        self.data = data

    def cuda(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.data


def audit(args):
    lib = ct.CDLL(str(args.lib.resolve()))
    lib.pd_run.argtypes = [ct.POINTER(Problem), INT, INT, PTR, ct.POINTER(INT)]
    packer = Packer(args.pack)
    with args.roots.open() as f:
        roots = {(int(r["layer"]), r["group"]): r for r in csv.DictReader(f)}
    context_c = args.bounds is not None
    encoder = ContextC(args.native) if context_c else args.native
    with (args.bounds or args.paired).open() as f:
        deltas = {
            (r["model"], int(r["layer"]), r["group"]): r for r in csv.DictReader(f)
        }
    opts = {}
    if args.mapped_c:
        from mapped import Mapped
        from report_mapped import read_manifest, validate

        mapped = read_manifest(args.mapped_sizes)
        opts["mapped"] = Mapped(args.mapped_c)
    base = tensors("base")
    cases = requests(["all"] if opts else ["all", "01", "02", "03", "04"])
    for cohort, models in COHORTS.items():
        variants = [tensors(k) for k in models]
        layers = range(36) if args.full else (0, 1, 2, 3, 18, 35)
        for i in layers:
            for g in GROUPS:
                x = mat(base, i, g)
                row = roots[i, g]
                mode = int(row["mode"])
                y = [mat(t, i, g) for t in variants]
                if not all(
                    t.dtype == np.dtype("<u2") and t.shape == x.shape for t in y
                ):
                    raise ValueError(("input", i, g))
                loader = Bank.direct12_c if context_c else Bank.direct12
                bank = loader(lib, packer, encoder, x, y, **opts)
                if (
                    bank.hashes[0] != row["sha256"]
                    or bank.sizes[0] != int(row["bytes"])
                    or bank.root_tag != 8 + mode
                    or bank.codes[0] != 0
                ):
                    raise ValueError(("base", i, g))
                for j, name in enumerate(models, 1):
                    d = deltas[name, i, g]
                    if opts and (code := validate(mapped[name, i, g])):
                        selected = mapped[name, i, g]
                        size, sha = int(selected["bytes_c"]), selected["hash_c"]
                    elif context_c:
                        stats = [d["tag"], *(d["stat" + str(k)] for k in range(1, 8))]
                        code = specialization(tuple(map(int, stats)))
                        size, sha = int(d["bytes"]), d["sha256"]
                    else:
                        code, size, sha = 17, int(d["bytes16"]), d["hash17"]
                    if (
                        bank.codes[j] != code
                        or bank.hashes[j] != sha
                        or bank.sizes[j] != size
                    ):
                        raise ValueError(("delta", name, i, g))
                starts = bank.pointers
                count = 0
                for case in cases:
                    active = int("0" in case)
                    v = len(case) - active
                    for req in (1, 2, 3, 5, 8):
                        ids = tuple(map(int, case[::-1] if req % 2 else case))
                        tokens = [
                            Tensor((1 if j else req, x.shape[1]))
                            for j in range(len(ids))
                        ]
                        command = bank.prepare_decode(tokens, ids=ids)
                        obs = [command.parts, command.kind, command.shared]
                        if starts != bank.pointers or obs != reference(
                            x.shape,
                            mode,
                            active,
                            v,
                            command.height,
                            context_c=context_c,
                            codes=tuple(bank.codes[s] for s in ids if s)
                            if opts
                            else (),
                        ):
                            raise ValueError((cohort, i, g, case, req))
                        count += 1
                bank.verify()
                yield (cohort, i, g, mode, bank.sizes[0], sum(bank.sizes[1:]), count)
                del command, bank, x, y
            print(cohort, i, flush=True)
        del variants


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    streams = p.add_mutually_exclusive_group(required=True)
    streams.add_argument("--paired", type=Path)
    streams.add_argument(
        "--bounds", type=Path, help="Original C streams for Direct12 + C"
    )
    for name in ("lib", "native", "pack", "roots", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--mapped-c", type=Path)
    p.add_argument("--mapped-sizes", type=Path)
    args = p.parse_args()
    if bool(args.mapped_c) != bool(args.mapped_sizes) or (
        args.mapped_c and not args.bounds
    ):
        p.error("--mapped-c requires --mapped-sizes and --bounds")
    fake = SimpleNamespace(bfloat16=2, float32=4, empty=Tensor, from_numpy=Storage)
    with patch.dict(sys.modules, torch=fake), args.out.open("x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["cohort", "layer", "group", "mode", "base_bytes", "delta_bytes", "plans"]
        )
        for row in audit(args):
            w.writerow(row)
            f.flush()
