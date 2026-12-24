"""Slot routing is independent of the allocator, CUDA and activation order."""
from itertools import combinations, permutations
from unittest import TestCase
from unittest.mock import patch

from decode.dispatch import DecodeBank, Engine, active_slots


class DispatchTests(TestCase):
    def test_every_nonempty_set_and_permutation(self):
        covered = 0
        for k in range(1, 6):
            for slots in combinations(range(5), k):
                supported = 0 in slots or slots == (1, 2, 3, 4)
                covered += supported
                for ids in permutations(slots):
                    if supported:
                        self.assertEqual(active_slots(ids, k), ids)
                    else:
                        with self.assertRaises(ValueError):
                            active_slots(ids, k)
        self.assertEqual(covered, 17)

    def test_defaults_preserve_fixed_four_and_five_slot_order(self):
        self.assertEqual(active_slots(None, 1), (0,))
        self.assertEqual(active_slots(None, 4), (1, 2, 3, 4))
        self.assertEqual(active_slots(None, 5), tuple(range(5)))
        for k in (0, 2, 3, 6):
            with self.assertRaises(ValueError):
                active_slots(None, k)

    def test_invalid_descriptors_fail_before_cuda(self):
        for ids, n in (([], 0), ([0], 2), ([0, 0], 2), ([False], 1), ([1, 2, 3, 4.], 4),
                       ([-1, 0], 2), ([0, 5], 2), ([1, 2], 2), ([0, 1, 2, 3, 4, 5], 6)):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                active_slots(ids, n)

    def test_route_uses_original_buffer_and_caller_order(self):
        bank = DecodeBank.__new__(DecodeBank)
        with patch('decode.dispatch.FullCommand') as full, patch('decode.dispatch.SelectiveCommand') as selective:
            for ids in ((0,), (3, 0), (1, 4, 2, 3), (4, 0, 3, 2, 1)):
                x = [object() for i in ids]
                out = [object() for i in ids]
                expected = selective if 0 in ids else full
                self.assertIs(bank.prepare_decode(x, ids=ids, out=out), expected.return_value)
                expected.assert_called_with(bank, x, out, ids)
            # A forced four-variant operator remains available for the fixed control.
            self.assertIs(bank.prepare_full(x, ids=ids, out=out), full.return_value)

    def test_pack_rejects_wrong_number_of_variants_before_upload(self):
        engine = Engine.__new__(Engine)
        with patch.object(engine, 'pack_streams') as encode:
            for k in (0, 1, 3, 5):
                with self.assertRaises(ValueError):
                    engine.pack(object(), [object()]*k)
            encode.assert_not_called()
            base, variants = object(), [object() for _ in range(4)]
            self.assertIs(engine.pack(base, variants), encode.return_value.joint.return_value)
            encode.assert_called_once_with(base, variants)
