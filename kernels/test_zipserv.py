import tempfile
import unittest
from pathlib import Path

import zipserv_build


class ZipTests(unittest.TestCase):
    def test_adapter_uses_active_upstream_selector_when_the_top_seven_are_split(self):
        raw=(b'// license\r\n#include <cuda.h>\r\n'
             b'// void analyzeExponentDistribution_BF16() { commented }\r\n'
             b'void analyzeExponentDistribution_BF16(__nv_bfloat16* matrix) {\r\n'
             b'    uint16_t bits = __bfloat16_as_ushort(matrix[i]);\r\n}\r\n'
             b'void another_function() {}\r\n')
        out=zipserv_build.selector_source(raw)
        self.assertIn(b'// license',out)
        self.assertIn(b'analyzeExponentDistribution_BF16(BF* matrix)',out)
        self.assertIn(b'memcpy(&bits, matrix+i, 2)',out)
        self.assertNotIn(b'commented',out)
        self.assertNotIn(b'another_function',out)
        with self.assertRaises(ValueError):
            zipserv_build.selector_source(raw.replace(b'__bfloat16_as_ushort',b'unknown'))

    def test_cpu_adapter_keeps_only_the_pinned_host_routine(self):
        start=b'__host__ int InitBF16MatrixTripleBitmap('
        raw=(b'// license\n#include "device.h"\n'+start+
             b'int n) {\nuint16_t bf16_bits = __bfloat16_as_ushort(val);\n'+
             b'auto pad = __float2bfloat16(0.0f);\nreturn num_global_tiles;\n}\n'+
             b'void not_the_cpu_encoder() {}\n')
        result=zipserv_build.cpu_source(raw)
        self.assertIn(b'// license',result)
        self.assertNotIn(b'device.h',result)
        self.assertIn(b'memcpy(&bf16_bits, &val, 2)',result)
        self.assertNotIn(b'__float2bfloat16',result)
        self.assertNotIn(b'not_the_cpu_encoder',result)
        with self.assertRaises(ValueError):
            zipserv_build.cpu_source(raw.replace(b'0.0f',b'1.0f'))

    def test_only_host_conversion_changes(self):
        # The adapter must also work without a checkout for CPU unit tests.
        with tempfile.TemporaryDirectory() as tmp:
            test = Path(tmp)/'L_API.cu'
            orig = b'gpu\r\nuint16_t bf16_bits = __bfloat16_as_ushort(val);\r\n'
            test.write_bytes(orig)
            patched = zipserv_build.patch_host(test.read_bytes())
            self.assertEqual(patched, b'gpu\r\nuint16_t bf16_bits; memcpy(&bf16_bits, &val, 2);\r\n')
            self.assertEqual(test.read_bytes(), orig)
            for bad in (b'',orig*2):
                with self.assertRaises(ValueError):
                    zipserv_build.patch_host(bad)

    def test_padded_extent(self):
        for i,n in ((1,8),(4,8),(8,8),(9,16),(16,16),(17,32),(32,32)):
            self.assertEqual(zipserv_build.extent(i), n)
        for i in (0,33):
            with self.assertRaises(ValueError):
                zipserv_build.extent(i)

    def test_root_directory_is_aligned_and_size_includes_guards(self):
        tags,size=zipserv_build.directory([4096,32,512,512,512,32,32],116)
        self.assertEqual(tags,[32,4128,4160,4672,5184,5696,5728,116])
        self.assertEqual(size,5760)
        for broken in ([0]*6,[8]*7):
            with self.assertRaises(ValueError):
                zipserv_build.directory(broken,116)
