"""The active benchmark CLI must not dispatch retired implementations."""
import contextlib
import io
import unittest

from benchmarks.suite import bench_options


class BenchmarkOptions(unittest.TestCase):
    def test_joint_defaults_and_independent_control(self):
        opts = bench_options(['--controls', '--cases', '1234:1', '01234:4'])
        self.assertTrue(opts.joint and opts.controls)
        self.assertEqual(opts.methods, ['u8s'])
        self.assertEqual(opts.order, 1)

    def test_zipserv_is_independent(self):
        opts = bench_options(['--methods', 'zip', '--cases', '1:1', '23:1,8', '01234:8'])
        self.assertFalse(opts.joint)
        self.assertEqual(opts.zip_splits, [8])
        self.assertEqual(opts.cases[1], '23:1,8')

    def test_fail_before_cuda(self):
        for args in ('--methods zip --rotate', '--methods zip --controls',
                     '--methods zip --joint', '--methods zip --zip-splits 3',
                     '--methods zip --cases 11:1', '--methods zip --workers 0',
                     '--groups 4', '--methods ans', '--methods c4', '--root zip',
                     '--samples 0', '--layer 18 --rotate'):
            with self.subTest(args=args), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                bench_options(args.split())
