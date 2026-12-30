"""Check Direct12 model order and storage accounting without a CUDA device."""
import unittest
from unittest.mock import Mock, call

import numpy as np

from decode import Engine


class DispatchTests(unittest.TestCase):
    def test_independent_upload_and_selection(self):
        weights = [np.full((16, 16), i, dtype='<u2') for i in range(5)]
        buffers = [Mock() for _ in weights]
        for i, buf in enumerate(buffers):
            buf.numel.return_value = 384 + 16*i
        engine = Engine.__new__(Engine)
        engine._upload = Mock(side_effect=buffers)
        bank = engine.pack_independent(weights[0], weights[1:])
        self.assertEqual(engine._upload.call_args_list, [call('r12', w) for w in weights])
        active = bank.select([0, 1, 2, 3])
        self.assertEqual(active.streams, buffers[1:])
        self.assertEqual(active.size, 400 + 416 + 432 + 448)
        self.assertEqual(bank.select([3, -1, 1]).streams, [buffers[4], buffers[0], buffers[2]])
        for invalid in ([-2], [0, 4]):
            with self.assertRaises(ValueError):
                bank.select(invalid)

    def test_mismatched_shapes_fail_before_upload(self):
        engine = Engine.__new__(Engine)
        engine._upload = Mock()
        with self.assertRaises(ValueError):
            engine.pack_independent(np.zeros((16, 16), '<u2'), [np.zeros((16, 32), '<u2')])
        engine._upload.assert_not_called()
