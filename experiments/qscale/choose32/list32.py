import json
import time
from pathlib import Path

import requests

d = Path("catalog")
d.mkdir(exist_ok=True)
url = (
    "https://huggingface.co/api/models?filter=base_model%3Afinetune%3AQwen%2FQwen3-32B&limit=1000"
    + "".join(
        "&expand=" + f
        for f in [
            "safetensors",
            "tags",
            "sha",
            "downloads",
            "siblings",
            "cardData",
            "gated",
        ]
    )
)
s = requests.Session()
p = 0
while url:
    f = d / f"page{p}.json"
    if f.exists():
        entries, url = json.loads(f.read_text())
    else:
        for j in range(6):
            try:
                r = s.get(url, timeout=45)
                r.raise_for_status()
                entries = r.json()
                url = r.links.get("next", {}).get("url")
                break
            except (requests.RequestException, ValueError) as ex:
                print(str(ex)[:130], flush=True)
                time.sleep(2 + j)
        else:
            raise RuntimeError("fetch")
        f.write_text(json.dumps([entries, url]))
    print(
        p,
        len(entries),
        sum(
            x.get("safetensors", {}).get("parameters", {}).get("BF16", 0)
            == 32_762_123_264
            for x in entries
        ),
        flush=True,
    )
    p += 1
