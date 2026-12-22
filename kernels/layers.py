"""Index verified BF16 checkpoints and fetch only the linear tensors for Decode."""
import argparse
import hashlib
import json
import math
import struct
import subprocess
import sys
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compression"))
from benchmark import MODELS, expected_shapes, load_shards

GROUPS = {"gate_up": ("gate", "up"), "down": ("down",), "qkv": ("q", "k", "v"), "o": ("o",)}
LAYERS = {"qwen3": [18, 0, 35], "llama": [16, 0, 31]}


def projection_keys(layer, group):
    part = 'mlp' if group in ('gate_up', 'down') else 'self_attn'
    return [f'model.layers.{layer}.{part}.{p}_proj.weight' for p in GROUPS[group]]


def projection_shape(shapes, layer, group):
    matrices = [shapes[key] for key in projection_keys(layer, group)]
    if len({d for _, d in matrices}) != 1:
        raise ValueError('Cannot concatenate matrices with different input sizes')
    return sum(n for n, _ in matrices), matrices[0][1]


def projection_sizes(family):
    shapes = expected_shapes(family)
    layers = sorted({int(k.split('.')[2]) for k in shapes if k.startswith('model.layers.')})
    return {(i, g): math.prod(projection_shape(shapes, i, g)) for i in layers for g in GROUPS}


def zip_offset(path, tensor):
    """Find an uncompressed PyTorch storage by content without unpickling on the GPU host."""
    prefix = memoryview(tensor).cast('B')[:64]
    with zipfile.ZipFile(path) as z, path.open('rb') as src:
        for f in z.infolist():
            if f.file_size != tensor.nbytes or f.compress_type != zipfile.ZIP_STORED:
                continue
            src.seek(f.header_offset + 26)
            lengths = struct.unpack('<HH', src.read(4))
            offset = src.tell() + sum(lengths)
            src.seek(offset)
            if src.read(len(prefix)) != prefix:
                continue
            src.seek(offset)
            if hashlib.sha256(src.read(f.file_size)).digest() == hashlib.sha256(tensor).digest():
                return offset
    raise ValueError(f"Cannot locate contiguous tensor in {path}")


def index_model(root, shards, shapes, layers):
    tensors = load_shards(root, shards, shapes)
    index = {}
    for layer in layers:
        for key, tensor in tensors.items():
            if not key.startswith(f'model.layers.{layer}.') or tensor.ndim != 2:
                continue
            proj = key.split('.')[-2].split('_')[0]
            if isinstance(tensor, np.memmap):
                base = tensor
                while isinstance(base.base, np.memmap):
                    base = base.base
                name = Path(base.filename).name
                offset = base.offset + tensor.ctypes.data - base.ctypes.data
            else:
                name = 'pytorch_model.bin'
                offset = zip_offset(root / name, tensor)
            if offset < 0 or offset + tensor.nbytes > shards[name]['size']:
                raise ValueError(f"Invalid range for {key}")
            index[f'{layer}.{proj}'] = [name, offset, list(tensor.shape), hashlib.sha256(tensor).hexdigest()]
    return index


def checked(data, record):
    if len(data) != 2 * math.prod(record[2]) or hashlib.sha256(data).hexdigest() != record[3]:
        raise ValueError(f'Wrong size or digest for {record[:3]}')
    return data


def extract(src, out, key, record):
    """src is a Path for local shards or a pinned HTTPS resolve URL."""
    name, offset, shape, _ = record
    size = 2 * math.prod(shape)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f'{key}.bf16'
    if dest.exists():
        checked(dest.read_bytes(), record)
        return
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        piece = Path(tmp) / 'piece'
        if isinstance(src, Path):
            with (src / name).open('rb') as f:
                f.seek(offset)
                piece.write_bytes(f.read(size))
        else:
            result = subprocess.run([
                'curl', '--proto', '=https', '-fsSL', '--range', f'{offset}-{offset+size-1}',
                '--retry', '4', '--connect-timeout', '20', '--max-time', '300',
                '--max-filesize', str(size), '-o', str(piece), '-w', '%{http_code}', f'{src}/{name}'
            ], capture_output=True)
            if result.returncode or result.stdout != b'206':
                raise RuntimeError(f'HTTP {result.stdout!r} curl {result.returncode} for {name} {key}')
        checked(piece.read_bytes(), record)
        piece.replace(dest)


def matrix(cache, index, layer, group):
    rows = []
    for name in GROUPS[group]:
        key = f'{layer}.{name}'
        record = index[key]
        raw = checked((cache / (key + '.bf16')).read_bytes(), record)
        rows.append(np.frombuffer(raw, dtype='<u2').reshape(record[2]))
    return np.concatenate(rows, axis=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('index','fetch'))
    p.add_argument('manifest', type=Path)
    p.add_argument('--weights', type=Path)
    p.add_argument('--cache', type=Path)
    p.add_argument('--family', choices=MODELS)
    p.add_argument('--layer', type=int)
    p.add_argument('--group', choices=GROUPS)
    p.add_argument('--workers', type=int, default=6)
    args = p.parse_args()
    families = [args.family] if args.family else list(MODELS)
    if args.action == 'index':
        if not args.weights:
            p.error('index requires --weights')
        def index_one(pair):
            fam, model = pair
            idx = index_model(args.weights / model, MODELS[fam][model]['shards'],
                              expected_shapes(fam), LAYERS[fam])
            print(f'Indexed {model} {len(idx)} tensors', file=sys.stderr, flush=True)
            return model, idx
        with ThreadPoolExecutor(args.workers) as pool:
            manifest = dict(pool.map(index_one, [(fam, m) for fam in families for m in MODELS[fam]]))
        args.manifest.write_text(json.dumps(manifest, sort_keys=True, separators=(',',':'))+'\n')
        return
    if not args.cache:
        p.error('fetch requires --cache')
    manifest = json.loads(args.manifest.read_text())
    jobs = []
    for fam in families:
        for layer in LAYERS[fam]:
            if args.layer is not None and layer != args.layer:
                continue
            for group in ([args.group] if args.group else GROUPS):
                for model, meta in MODELS[fam].items():
                    src = (args.weights / model if args.weights else
                           f"https://huggingface.co/{meta['repo']}/resolve/{meta['revision']}")
                    for proj in GROUPS[group]:
                        key = f'{layer}.{proj}'
                        record = manifest[model][key]
                        if record[0] not in meta['shards'] or list(expected_shapes(fam)[
                            f"model.layers.{layer}.{'mlp' if group in ('gate_up','down') else 'self_attn'}.{proj}_proj.weight"
                        ]) != record[2]:
                            raise ValueError(f'Invalid projection {model} {key}')
                        jobs.append((src, args.cache / model, key, record))
    if not jobs:
        p.error('no matching layers')
    failures = []
    def fetch(job):
        tag = f'{job[1].name}/{job[2]}'
        try:
            extract(*job)
            print('OK', tag, flush=True)
        except Exception as exc:
            failures.append(tag)
            print('ERROR', tag, exc, flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(fetch, jobs))
    print(f'Verified {len(jobs)-len(failures)}/{len(jobs)} tensors')
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
