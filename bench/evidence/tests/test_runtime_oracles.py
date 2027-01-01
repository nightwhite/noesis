from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from bench.evidence.runtime_oracles import canonical, decode_block, verify, validate_layout, input_bytes, layout


class OracleTests(unittest.TestCase):
    def test_bad_middle_message_and_wrap(self):
        src = struct.pack("<1030Q", *range(1030))
        out = canonical("ring", src)
        final = struct.unpack("<1024Q",out[-8192:])
        self.assertEqual((final[1000],final[999]),(1024,1023))
        self.assertEqual(out[8:-8192],src)
        out=bytearray(out); out[2408]^=1
        with self.assertRaises(ValueError):
            verify("ring",src,out)

    def test_valid_but_noncanonical_compression(self):
        src=b"abcabcabcabcabcabcabc"
        other=bytes([len(src)-1])+src
        self.assertEqual(decode_block(other,len(src)),src)
        with self.assertRaises(ValueError):
            verify("lz4",src,other)

    def test_csv_wrong_interior_offset(self):
        src=b'a,"b,""c""\n",d\r\n'
        want=struct.pack("<QIII",1<<32|3,1,12,15|1<<31)
        self.assertEqual(canonical("csv",src),want)
        with self.assertRaises(ValueError):
            verify("csv",src,want[:12]+struct.pack("<I",3)+want[16:])

    def test_different_scratch_contract_rejected(self):
        cfg=layout("lz4",8192)
        for key,val in (("scratch_bytes",8192),("scratch_init","prezeroed"),("dst_bytes",1)):
            with self.assertRaises(ValueError):
                validate_layout("lz4",8192,{**cfg,key:val})

    def test_empty_and_short_tail(self):
        for case in ("ring","lz4","csv"):
            verify(case,b"",canonical(case,b""))
        for n in (1,11,12,63,64,65,128,129,130):
            src=input_bytes("lz4",n)
            self.assertEqual(decode_block(canonical("lz4",src),n),src)
        for bad in (b"\x80\0\0",b"\x7fX",b"\xff"):
            with self.assertRaises(ValueError):
                decode_block(bad,10)

    def test_canary_rejects_bad_worker(self):
        fixtures=Path(__file__).resolve().parents[1]/"runtime_fixtures"
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.assertTrue((fixtures/"driver.c").is_file(),"missing native driver")
            subprocess.run(["cc","-O2",fixtures/"driver.c","-ldl","-o",root/"driver"],check=True)
            (root/"bad.c").write_text("#include <stdint.h>\n#include <stddef.h>\nuint64_t noesis_csv_scan_delims(const uint8_t*s,size_t n,uint32_t*t,size_t m){t[m]=1;return 0;}")
            subprocess.run(["cc","-shared","-fPIC",root/"bad.c","-o",root/"bad.so"],check=True)
            (root/"in").write_bytes(b"abc")
            p=subprocess.run([root/"driver","csv",root/"bad.so",root/"in",root/"out"],capture_output=True)
            self.assertNotEqual(p.returncode,0)
            self.assertIn(b"canary",p.stderr)
