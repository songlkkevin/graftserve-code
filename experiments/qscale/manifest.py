"""Extract verified file offsets from pinned Hub JSON and safetensors headers."""

import argparse
import json
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

SPECS = {
    "14": ("40c069824f4251a91eefaf281ebe4c544efd3e18", 40, 5120, 17408),
    "32": ("9216db5781bf21249d130ec9da846c4624c16137", 64, 8192, 25600),
}


def request(url, header=False):
    headers = {"Accept-Encoding": "identity"}
    if header:
        headers["Range"] = "bytes=0-131071"
    for j in range(6):
        try:
            with requests.get(
                url, headers=headers, stream=True, timeout=(15, 35)
            ) as res:
                if res.status_code == 429:
                    delay = res.headers.get("Retry-After", "")
                    delay = int(delay) if delay.isdigit() else 30
                    print(url.rsplit("/", 1)[1], "limited", delay, flush=True)
                    time.sleep(delay)
                    continue
                res.raise_for_status()
                if not header:
                    return res.json()
                m = re.fullmatch(
                    r"bytes 0-131071/(\d+)", res.headers.get("Content-Range", "")
                )
                if res.status_code != 206 or not m:
                    raise ValueError((url, res.status_code, "missing header range"))
                length = int.from_bytes(res.raw.read(8), "little")
                if not 0 < length <= 131064:
                    raise ValueError((url, "header length", length))
                meta = json.loads(res.raw.read(length))
                return 8 + length, int(m[1]), meta
        except requests.RequestException as exc:
            print(url.rsplit("/", 1)[1], type(exc).__name__, flush=True)
            time.sleep(j + 1)
    raise RuntimeError(url)


def header_for(args):
    prefix, filename, jobs = args
    if not re.fullmatch(r"model(-\d+-of-\d+)?\.safetensors", filename):
        raise ValueError(filename)
    base, size, meta = request(prefix + filename, True)
    out = {}
    for key, ident, shape in jobs:
        row = meta[key]
        start, stop = row["data_offsets"]
        if not (
            row["dtype"] == "BF16"
            and row["shape"] == list(shape)
            and 0 <= start < stop <= size - base
            and stop - start == 2 * shape[0] * shape[1]
        ):
            raise ValueError((key, row, size))
        out[ident] = [filename, base + start, stop - start]
    return out


def one(family, entry, worker, selected=None):
    repo, revision = entry["repo"], entry["revision"]
    prefix = f"https://huggingface.co/{repo}/resolve/{revision}/"
    if entry.get("layout") == "single":
        mapping = None
    else:
        mapping = request(
            prefix.replace("/resolve/", "/raw/") + "model.safetensors.index.json"
        )["weight_map"]
    _, layers, q, ff = SPECS[family]
    parts = {
        "q": (q, 5120),
        "k": (1024, 5120),
        "v": (1024, 5120),
        "o": (5120, q),
        "gate": (ff, 5120),
        "up": (ff, 5120),
        "down": (5120, ff),
    }
    jobs = defaultdict(list)
    for i in selected or (0, layers // 2, layers - 1):
        for proj, shape in parts.items():
            mod = "self_attn" if len(proj) == 1 else "mlp"
            key = f"model.layers.{i}.{mod}.{proj}_proj.weight"
            filename = mapping[key] if mapping is not None else "model.safetensors"
            jobs[filename].append((key, f"{i}.{proj}", shape))
    tensors = {}
    for row in worker.map(header_for, [(prefix, k, v) for k, v in jobs.items()]):
        tensors.update(row)
    if len(tensors) != 21:
        raise ValueError((repo, len(tensors)))
    return {"repo": repo, "revision": revision, "tensors": tensors}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--models", nargs="+")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    manifests = {}
    results = {}
    with ThreadPoolExecutor(args.workers) as io, ThreadPoolExecutor(4) as pool:
        work = {}
        for family, (sha, *_) in SPECS.items():
            path = args.root / family
            models = json.loads((path / "models.json").read_text())
            entries = [
                {"id": "base", "repo": f"Qwen/Qwen3-{family}B", "revision": sha},
                *models,
            ]
            manifest = path / "slices.json"
            results[family] = (
                json.loads(manifest.read_text()) if manifest.exists() else {}
            )
            manifests[family] = manifest
            for item in entries:
                mid = item["id"]
                if mid in results[family]:
                    if any(
                        item[f] != results[family][mid][f] for f in ("repo", "revision")
                    ):
                        raise ValueError((family, mid, "stale manifest"))
                    continue
                if not args.models or mid in args.models:
                    work[pool.submit(one, family, item, io)] = (family, mid)
        for future in as_completed(work):
            family, mid = work[future]
            results[family][mid] = future.result()
            temp = manifests[family].with_suffix(".tmp")
            temp.write_text(
                json.dumps(results[family], indent=2, sort_keys=True) + "\n"
            )
            temp.replace(manifests[family])
            print(family, mid, len(results[family][mid]["tensors"]), flush=True)


if __name__ == "__main__":
    main()
