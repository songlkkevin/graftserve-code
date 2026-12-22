from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np


class PackTests(unittest.TestCase):
    def setUp(self):
        src = Path(__file__).resolve().parent
        import packing
        if not hasattr(type(self), 'codec'):
            tmp = tempfile.TemporaryDirectory()
            type(self).addClassCleanup(tmp.cleanup)
            so = Path(tmp.name) / "pack.so"
            subprocess.run(["c++","-std=c++17","-O2","-Wall","-Wextra","-Werror","-fPIC","-shared",
                            str(src/"pack.cpp"), str(src.parent/"compression"/"codec.cpp"),"-o",str(so)],
                           check=True)
            type(self).codec = packing.Packer(so)

    def test_mma_operand_order(self):
        a = np.arange(32*32,dtype='<u2').reshape(32,32)
        view = self.codec.root(a).view('<u2').reshape(4,32,8)
        self.assertEqual(view[0,0].tolist(),[0,1,256,257,8,9,264,265])
        self.assertEqual(view[3,31].tolist(),[758,759,1014,1015,766,767,1022,1023])
        self.assertEqual(len(np.unique(view)),1024)
        with self.assertRaises(ValueError):
            self.codec.root(a[:15])

    def test_raw_root_inverse_uses_only_packed_bits(self):
        a=np.arange(65536,dtype='<u2').reshape(128,512)
        stream=self.codec.root(a)
        np.testing.assert_array_equal(self.codec.unpack('root',a^65535,stream),a)
        for invalid in (stream[:-1],np.append(stream,np.uint8(0))):
            with self.assertRaises(ValueError):
                self.codec.unpack('root',a,invalid)

    def test_gpu_streams_roundtrip_and_charge_exceptions(self):
        root = np.arange(65536,dtype='<u2').reshape(16,4096)
        zero = root * 0
        for codec in ('c4','ans','ans1','ans2','ans4','ans8','ans8r','u8','u8p','u8v','u8s'):
            for a, b in ((root,zero),(zero,root),(root,root),(root,root^65535)):
                stream = self.codec.pack(codec,a,b)
                self.assertGreater(stream.nbytes,0)
                np.testing.assert_array_equal(self.codec.unpack(codec,a,stream),b)
                with self.assertRaises(ValueError):
                    self.codec.unpack(codec,a,stream[:len(stream)//3])
                with self.assertRaises(ValueError):
                    self.codec.pack(codec,a,b[:8])
        c4=self.codec.pack('c4',root,root)
        self.assertEqual(c4[:4].tobytes(), b'BFX1')
        self.assertEqual(c4.nbytes, 20+256*37)
        self.assertEqual(self.codec.pack('c4',zero,zero^65535).nbytes, 20+256*(38+3*256))

    def test_ans_one_table_accepts_partial_restart_and_raw_tail(self):
        rng=np.random.default_rng(17)
        a=np.full((16,272),0x3e00,dtype='<u2')
        b=(a+rng.integers(-127,128,size=a.shape)).astype('<u2')
        b[11:,:]=0x8000
        b[0,0]=0x3d80  # zero is the escape code
        for x in (a,b,a^0x8000):
            raw=self.codec.pack('ans1',a,x)
            np.testing.assert_array_equal(self.codec.unpack('ans1',a,raw),x)
            bad=raw.copy()
            bad[8192:8196]=0
            with self.assertRaises(ValueError):
                self.codec.unpack('ans1',a,bad)
            with self.assertRaises(ValueError):
                self.codec.unpack('ans1',a,raw[:-2])

    def test_signed_byte_boundaries_and_cross_sign_escapes(self):
        a=np.full((16,16),0xbe00,dtype='<u2')
        b=a.copy()
        b[0,:2]=[0xbd80,0xbe7f]  # -128, +127 in the raw, negative-sign domain
        b[1,0]=0xbe80
        b[3,2]=0x3e00
        b[7,6]=0xbd7f
        for codec,expected in (('u8',256+8+3*8),('u8p',256+3*16)):
            stream=self.codec.pack(codec,a,b)
            self.assertEqual(len(stream),expected)
            np.testing.assert_array_equal(self.codec.unpack(codec,a,stream),b)
            with self.assertRaises(ValueError):
                self.codec.unpack(codec,a,stream[:-1])
        # Ensure a legal all-zero biased word does not alias an escape.
        b[:]=0xbd80
        for codec in ('u8','u8p','u8v','u8s'):
            stream=self.codec.pack(codec,a,b)
            np.testing.assert_array_equal(self.codec.unpack(codec,a,stream),b)

    def test_twelve_bit_root_signs_exponent_escapes_and_zero_tag(self):
        grid=np.arange(65536,dtype='<u2').reshape(128,512)
        common=(grid&0x87ff)|0x3800
        for base in (common,grid,grid*0,np.full_like(grid,0x3800)):
            stream=self.codec.pack('r12',base,None)
            restored=self.codec.unpack('r12',base^65535,stream)
            np.testing.assert_array_equal(restored,base)
            with self.assertRaises(ValueError):
                self.codec.unpack('r12',base,stream[:-1])
        safe=common|0x1
        self.assertEqual(len(self.codec.pack('r12',safe,None)),3*safe.size//2)
        safe[0,0]=0x37ff
        safe[0,1]=0x4000
        self.assertEqual(len(self.codec.pack('r12',safe,None)),3*safe.size//2+16)

    def test_half_fragment_pointer(self):
        a=np.full((16,16),0x3fa0,dtype='<u2')
        b=a.copy()
        b[0,0]=0xc040
        b[8,0]=0xff80  # same four-value escape
        b[8,8]=0x4100  # other four-value escape
        stream=self.codec.pack('u8s',a,b)
        self.assertEqual(len(stream),256+16)
        np.testing.assert_array_equal(self.codec.unpack('u8s',a,stream),b)
        for i in (0,4):
            bad=stream.copy()
            bad[i:i+4]=0
            with self.assertRaises(ValueError):
                self.codec.unpack('u8s',a,bad)

    def test_anchor_prefix_and_exact_base_sidecar(self):
        bits=np.arange(65536,dtype='<u2').reshape(128,512)
        ordinary=(bits&0x87ff)|0x3800
        for base in (ordinary,bits,np.full_like(bits,0x3b00),bits^32768):
            raw=self.codec.pack('anchor',base,None)
            original=self.codec.root(base).view('<u2')
            # The first N bytes must be enough to construct the predictor.
            mag=np.clip(original&32767,0x3800,0x3fff)
            expected=((original>>8)&128)|((mag>>4)&127)
            np.testing.assert_array_equal(raw[:base.size],expected)
            np.testing.assert_array_equal(self.codec.unpack('anchor',base^65535,raw),base)
            with self.assertRaises(ValueError):
                self.codec.unpack('anchor',base,raw[:-1])
            for b in (base,ordinary,base^65535):
                stream=self.codec.pack('a8',base,b)
                # Losing low bits of the original cannot affect leaf restore.
                safe=(base&0x87f0)|0x3808 if base is ordinary else base
                np.testing.assert_array_equal(self.codec.unpack('a8',safe,stream),b)
        base=np.full_like(bits,0xb96d)
        self.assertEqual(len(self.codec.pack('anchor',base,None)),base.size*3//2)
        # Predictor is the centre 0xb968, so these residuals fit exactly.
        b=np.full_like(base,0xb9e7)
        b[0,0]=0xb8e8
        self.assertEqual(len(self.codec.pack('a8',base,b)),base.size)
        b[0,0]-=1
        self.assertEqual(len(self.codec.pack('a8',base,b)),base.size+8)

    def test_four_value_escapes_follow_load_instruction_order(self):
        a=np.full((16,16),0x3c00,dtype='<u2')
        b=a^0x8000
        stream=self.codec.pack('u8s',a,b)
        words=stream[:256].view('<u4').reshape(32,2)
        np.testing.assert_array_equal(words[:,0],np.arange(32)+32)
        np.testing.assert_array_equal(words[:,1],np.arange(32)+64)
        np.testing.assert_array_equal(self.codec.unpack('u8s',a,stream),b)

    def test_vector_pairs_keep_the_pointer_payload(self):
        rng=np.random.default_rng(1)
        a=np.full((16,48),0x3f80,dtype='<u2')
        b=(a+rng.integers(-150,150,size=a.shape)).astype('<u2')
        basic=self.codec.pack('u8p',a,b)
        packed=self.codec.pack('u8v',a,b)
        np.testing.assert_array_equal(packed[:512].reshape(32,2,8),basic[:512].reshape(2,32,8).transpose(1,0,2))
        np.testing.assert_array_equal(packed[512:],basic[512:])
        np.testing.assert_array_equal(self.codec.unpack('u8v',a,packed),b)

    def test_joint_octets_and_six_bit_bypass(self):
        a=np.full((48,272),0x3c00,dtype='<u2')
        b=(a+np.arange(a.size).reshape(a.shape)%256-160).astype('<u2')
        b[0,0]=a[0,0]-161
        b[32:,1::5]=0xffc0
        for src,target in ((a,b),(a^32768,b^32768)):
            raw=self.codec.pack('ans8',src,target)
            np.testing.assert_array_equal(self.codec.unpack('ans8',src,raw),target)
            with self.assertRaises(ValueError):
                self.codec.unpack('ans8',src,raw[:-16])

    def test_register_ans_bounded_state_partial_chunk_and_literal_addresses(self):
        rng=np.random.default_rng(5)
        a=np.full((272,272),0xbda4,dtype='<u2')
        d=rng.integers(-160,96,size=a.shape)
        b=(a+d).astype('<u2')
        c=b.copy()
        c[:,::7]^=0x8000
        size=8192+256*((a.size+4095)//4096)+3*a.size//4
        for target in (a,b,c,a^0x8000):
            raw=self.codec.pack('ans8r',a,target)
            np.testing.assert_array_equal(self.codec.unpack('ans8r',a,raw),target)
            with self.assertRaises(ValueError):
                self.codec.unpack('ans8r',a,raw[:-1])
            self.assertEqual((len(raw)-size)%16,0)
            if target is a:
                self.assertEqual(len(raw),size)
        self.assertEqual(len(raw),size+2*a.size)
        raw[size-3*a.size//4:size-3*a.size//4+4]=0
        with self.assertRaises(ValueError):
            self.codec.unpack('ans8r',a,raw)

    def test_joint_highs_keep_all_sixteen_low_nibbles(self):
        rng=np.random.default_rng(123)
        for n in (16,32):
            base=np.full((n,272),0xbc00,dtype='<u2')
            delta=rng.integers(-136,120,size=base.shape)
            delta[:,::3]=rng.integers(-8,8,size=delta[:,::3].shape)
            b=(base+delta).astype('<u2')
            b[3,::23]^=32768
            raw=self.codec.pack('ans4',base,b)
            np.testing.assert_array_equal(self.codec.unpack('ans4',base,raw),b)
            with self.assertRaises(ValueError):
                self.codec.unpack('ans4',base,raw[:-8])

    def test_joint_ans_handles_dictionary_misses_and_validates_stream_end(self):
        # Every biased byte pair occurs at least once in the first word of a lane.
        a=np.full((256,2048),0x3f80,dtype='<u2')
        b=a.copy()
        i=np.arange(65536)
        b.reshape(-1,8)[:,0]=0x3f00+(i&255)
        b.reshape(-1,8)[:,1]=0x3f00+(i>>8)
        for target in (a,b,b^0x8000):
            data=self.codec.pack('ans2',a,target)
            np.testing.assert_array_equal(self.codec.unpack('ans2',a,data),target)
            with self.assertRaises(ValueError):
                self.codec.unpack('ans2',a,data[:-4])
        self.assertLess(len(self.codec.pack('ans2',a,a)),a.nbytes//4)

    def test_mixed_ulp_and_warp_renormalization(self):
        rng = np.random.default_rng(123)
        for shape in ((32,256), (32,2048), (16,4096)):
            base = rng.integers(0,65536,size=shape,dtype='<u2')
            delta = rng.geometric(0.2,size=shape)
            target = (base + delta).astype('<u2')
            target[::5,::4] ^= 32768
            for codec in ('ans','c4','ans1','ans2','ans4','ans8','ans8r','u8','u8p','u8v','u8s'):
                stream = self.codec.pack(codec,base,target)
                np.testing.assert_array_equal(self.codec.unpack(codec,base,stream),target)

if __name__ == '__main__':
    unittest.main()
