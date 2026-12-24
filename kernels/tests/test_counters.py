import io
import unittest

from benchmarks.counters import aggregate


class CounterTests(unittest.TestCase):
    def test_includes_every_kernel_once_and_weights_utilization_by_duration(self):
        rows = [
            {'counter':'gs000001','method':'u8s'},
            {'counter':'gs000002','method':'cublas'},
        ]
        data = '''"ID","Kernel Name","dram__bytes_read.sum","dram__bytes_write.sum","gpu__time_duration.sum","dram__throughput.avg.pct_of_peak_sustained_elapsed","sm__throughput.avg.pct_of_peak_sustained_elapsed"
"","","byte","byte","ns","%","%"
"0","gs000001","16","12","1000","11","40"
"1","gs000001","84","8","3000","59","20"
"2","gs000002","128","8","2000","91","10"
'''
        records = aggregate(rows,io.StringIO(data))
        self.assertEqual(records[0]['dram_read'],100)
        self.assertEqual(records[0]['dram_write'],20)
        self.assertEqual(records[0]['kernels'],2)
        self.assertEqual(records[0]['dram_pct'],47)
        self.assertEqual(records[0]['sm_pct'],25)
        self.assertEqual(records[1]['dram_pct'],91)
        # Existing archived .counts files omit durations and must still match.
        self.assertNotIn('profile_ns', records[0])
        timed = aggregate(rows, io.StringIO(data), include_duration=True)
        self.assertEqual([r['profile_ns'] for r in timed], [4000, 2000])
        split = data.replace('"gs000002"', '"gs000002/nvjet_splitK_TNT"')
        split += '"3","gs000002/void cublasLt::splitKreduce_kernel<int>","24","16","250","60","10"\n'
        record = aggregate(rows, io.StringIO(split), include_duration=True)[1]
        self.assertEqual((record['kernels'], record['reductions'], record['profile_ns']), (2, 1, 2250))
        self.assertEqual((record['dram_read'], record['dram_write']), (152, 24))
        # A pure device-to-device copy may use no profiled CUDA kernel.
        copy=dict(kind='export',method='copy',counter='gs000003')
        partial=aggregate([*rows,copy],io.StringIO(data))
        self.assertEqual(partial[:-1],records)
        self.assertEqual(partial[-1]['kernels'],0)
        self.assertIsNone(partial[-1]['dram_read'])
        self.assertIsNone(partial[-1]['dram_pct'])
        for bad in (dict(copy,kind='native'),dict(copy,method='u8s'),
                    dict(copy,counter='gs000001')):
            with self.assertRaises(ValueError):
                aggregate([*rows,bad],io.StringIO(data))
        actual='==PROF== started\n'+data.replace('gs000001','gs000001/void gs::block()')+'==PROF== end\n'
        self.assertEqual(aggregate(rows,io.StringIO(actual)),records)
        with self.assertRaises(ValueError):
            aggregate(rows,io.StringIO(data.replace('gs000002','unknown')))
        with self.assertRaises(ValueError):
            aggregate(rows,io.StringIO(data.replace('"byte"','"Mbyte"')))
        for bad in (data.replace('"2","gs000002"','"1","gs000002"'),
                    data.replace('"1000"','"0"'),data.replace('"%"','"ratio"'),
                    data.replace('"59"','"nan"'),data.replace('"84"','"84.5"')):
            with self.assertRaises(ValueError):
                aggregate(rows,io.StringIO(bad))
