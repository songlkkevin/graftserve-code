import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np


class LayerTests(unittest.TestCase):
    def setUp(self):
        from benchmarks import layers
        self.layers = layers
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_pinned_slices_keep_gate_up_order_and_reject_corruption(self):
        src = self.root / "toy"
        src.mkdir()
        names = ["model.layers.18.mlp.up_proj.weight", "model.layers.18.mlp.gate_proj.weight"]
        h = json.dumps({k: dict(data_offsets=[8*i, 8*i+8], shape=[2,2], dtype="BF16")
                        for i,k in enumerate(names)}).encode()
        content = len(h).to_bytes(8, "little") + h + bytes(range(16))
        p = src / "a.safetensors"
        p.write_bytes(content)
        shards = {p.name: dict(size=len(content), sha256=hashlib.sha256(content).hexdigest())}
        index = self.layers.index_model(src, shards, dict.fromkeys(names,(2,2)), [18])
        self.assertEqual(index['18.gate'][1], len(content)-8)
        cache = self.root / "out"
        for key, record in index.items():
            self.layers.extract(src, cache, key, record)
        m = self.layers.matrix(cache, index, 18, 'gate_up')
        self.assertEqual(m.shape, (4,2))
        self.assertEqual(m.tobytes(), bytes(range(8,16)) + bytes(range(8)))
        (cache / "18.up.bf16").write_bytes(bytes(8))
        with self.assertRaises(ValueError):
            self.layers.matrix(cache, index, 18, 'gate_up')
        p.write_bytes(content[:-1]+b'!')
        with self.assertRaises(ValueError):
            self.layers.extract(src, self.root / "bad", '18.gate', index['18.gate'])

    def test_stored_zip_tensor_offsets_are_exact(self):
        p = self.root/'saved.bin'
        with zipfile.ZipFile(p, 'w') as z:
            z.writestr('archive/data/0', bytes(200))
            z.writestr('archive/data/1', bytes(range(200)))
        a = np.arange(200, dtype='u1').view('<u2')
        offset = self.layers.zip_offset(p,a)
        self.assertEqual(p.read_bytes()[offset:offset+200], a.tobytes())

if __name__ == '__main__':
    unittest.main()
