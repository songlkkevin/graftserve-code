"""Pinned, resumable safetensors fetch. Only the current target lives in scratch."""

import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

BASE = {
    14: ("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"),
    32: ("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"),
}
ROOT = Path(os.environ.get("QS_WORK", ".")).resolve()
CACHE = Path(os.environ.get("QS_CACHE", ROOT / "cache")).resolve()
CHUNK = 64 << 20
local = threading.local()


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for buf in iter(lambda: f.read(8 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def save(p, item):
    tmp = p.with_suffix(".writing")
    tmp.write_text(json.dumps(item, indent=2) + "\n")
    tmp.replace(p)


def metadata(size, name, repo, revision):
    if not (
        re.fullmatch(r"[\w.-]+/[\w.-]+", repo)
        and re.fullmatch("[a-f0-9]{40}", revision)
        and re.fullmatch(r"(base|s\d\d)", name)
    ):
        raise ValueError("bad model ID")
    path = ROOT / str(size) / (name + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        item = json.loads(path.read_text())
        if (item["repo"], item["revision"]) != (repo, revision):
            raise ValueError("model ID already allocated")
        return item
    r = requests.get(
        f"https://huggingface.co/api/models/{repo}/revision/{revision}",
        params={"blobs": "true"},
        timeout=40,
    )
    r.raise_for_status()
    info = r.json()
    if info["sha"] != revision:
        raise ValueError(repo)
    shards = {}
    for t in info["siblings"]:
        f = t["rfilename"]
        if re.fullmatch(r"model(-\d+-of-\d+)?\.safetensors", f):
            shards[f] = {"sha256": t["lfs"]["sha256"], "size": t["size"]}
    if (
        not shards
        or not size * 1.7e9 < sum(v["size"] for v in shards.values()) < size * 2.3e9
    ):
        raise ValueError(("unexpected checkpoint size", repo))
    item = {"repo": repo, "revision": revision, "shards": shards}
    save(path, item)
    return item


def get_chunk(job):
    url, p, n, start, marker = job
    if marker.exists():
        return 0
    if not hasattr(local, "session"):
        local.session = requests.Session()
    end = min(start + CHUNK, n) - 1
    for i in range(9):
        delay = min(60, 2**i)
        try:
            with local.session.get(
                url,
                params={"range_start": start, "try": i},
                headers={
                    "Range": f"bytes={start}-{end}",
                    "Accept-Encoding": "identity",
                },
                timeout=(15, 90),
                stream=True,
            ) as r:
                if r.headers.get("Retry-After", "").isdigit():
                    delay = max(delay, int(r.headers["Retry-After"]))
                if (
                    r.status_code != 206
                    or r.headers.get("Content-Range") != f"bytes {start}-{end}/{n}"
                ):
                    raise ValueError(f"HTTP {r.status_code}")
                with p.open("r+b", buffering=0) as out:
                    out.seek(start)
                    for buf in r.iter_content(1 << 20):
                        if out.tell() + len(buf) > end + 1:
                            raise OSError("oversize")
                        out.write(buf)
                    if out.tell() != end + 1:
                        raise OSError("truncated")
            marker.touch()
            return end + 1 - start
        except (ValueError, requests.RequestException, OSError) as e:
            if i in (0, 4, 8):
                log(
                    "retry",
                    p.name,
                    start,
                    i,
                    type(e).__name__,
                    str(e) if type(e) is ValueError else "",
                    delay,
                )
            if i == 8:
                raise RuntimeError((p, start)) from None
            time.sleep(delay)


def fetch(size, name, repo, rev, workers=16):
    record = metadata(size, name, repo, rev)
    dest = CACHE / str(size) / name
    dest.mkdir(parents=True, exist_ok=True)
    plan = dest / "spec.json"
    if plan.exists() and json.loads(plan.read_text()) != record:
        raise ValueError("cache mismatch")
    save(plan, record)
    ready = dest / "ready"
    if ready.is_file() and all(
        (dest / f).is_file() and (dest / f).stat().st_size == meta["size"]
        for f, meta in record["shards"].items()
    ):
        return dest
    ready.unlink(missing_ok=True)
    jobs = []
    for f, meta in record["shards"].items():
        p = dest / f
        n = meta["size"]
        mark = dest / (f + ".parts")
        if not p.exists():
            if mark.exists():
                for j in range(0, n, CHUNK):
                    (mark / str(j)).unlink(missing_ok=True)
            if shutil.disk_usage(CACHE).free < n + (65 << 30):
                raise OSError("low scratch space")
            with p.open("xb") as out:
                out.truncate(n)
        if p.stat().st_size != n:
            raise ValueError(f)
        mark.mkdir(exist_ok=True)
        for j in range(0, n, CHUNK):
            jobs.append(
                (
                    f"https://huggingface.co/{repo}/resolve/{rev}/{f}",
                    p,
                    n,
                    j,
                    mark / str(j),
                )
            )
    log("start", repo, len(jobs))
    t = time.monotonic()
    total = 0
    with ThreadPoolExecutor(workers) as pool:
        tasks = [pool.submit(get_chunk, j) for j in jobs]
        for k, job in enumerate(as_completed(tasks), 1):
            total += job.result()
            if k % 32 == 0 or k == len(tasks):
                log(
                    name,
                    k,
                    len(tasks),
                    round(total / 1e9, 2),
                    "GB",
                    round(total / 1e6 / (time.monotonic() - t), 1),
                    "MB/s",
                )

    def verify(item):
        f, meta = item
        if digest(dest / f) != meta["sha256"]:
            for j in range(0, meta["size"], CHUNK):
                (dest / (f + ".parts") / str(j)).unlink(missing_ok=True)
            raise ValueError(("hash mismatch", f))

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(verify, record["shards"].items()))
    ready.touch()
    log("verified", repo)
    return dest


if __name__ == "__main__":
    size = int(sys.argv[1])
    fetch(
        size,
        sys.argv[2],
        *(sys.argv[3:5] or BASE[size]),
        workers=int(os.getenv("WORKERS", "16")),
    )
