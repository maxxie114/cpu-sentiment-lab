"""No network, model imports, downloads, or filesystem writes. Same invented payload only."""
import io,hashlib,unittest,json
from types import SimpleNamespace
import return_stream as t
from probe import make_bytes

class Transport(unittest.TestCase):
    def setUp(self):self.data=make_bytes();self.size=len(self.data);self.sha=t.digest(self.data)
    def test_expected_probe(self):
        self.assertEqual(self.size,8193);self.assertEqual(self.sha,'e67729de31cb2abbbc6b852ac5be2391cbe887a2ba6e502273dad7400cc03e0f')
    def test_equal(self):
        s=hashlib.sha256();z=t.transfer(io.BytesIO(self.data).read,s.update,self.size,self.sha);self.assertEqual(s.hexdigest(),self.sha);self.assertEqual(z['max_chunk'],4096);self.assertEqual(z['data_chunks'],3)
    def fail(self,data):
        n=[]
        with self.assertRaises(t.Refused):t.transfer(io.BytesIO(data).read,lambda chunk:n.append(len(chunk)),self.size,self.sha)
        self.assertLess(sum(n),self.size)
    def test_prevent_prefix_acceptance(self):self.fail(self.data+b'!')
    def test_truncated(self):self.fail(self.data[:-1])
    def test_last_byte(self):self.fail(self.data[:-1]+bytes([self.data[-1]^1]))
    def test_missing(self):self.fail(b'')
    def test_cap(self):
        with self.assertRaises(t.Refused):t.validate_size(t.LIMIT+1)
    def test_limit_exact(self):t.validate_size(13500000)
    def test_wrong_header(self):
        with self.assertRaises(t.Refused):t.response_check(SimpleNamespace(status_code=200,headers={'Content-Length':str(self.size+1)}),self.size)
    def test_partial(self):
        with self.assertRaises(t.Refused):t.response_check(SimpleNamespace(status_code=206,headers={}),self.size)
    def test_implicit_encoding(self):
        with self.assertRaises(t.Refused):t.response_check(SimpleNamespace(status_code=200,headers={'Content-Encoding':'gzip'}),self.size)
    def test_extra_redirect(self):
        with self.assertRaises(t.Refused):t.response_check(SimpleNamespace(status_code=302,headers={}),self.size)
    def test_plain_http(self):
        with self.assertRaises(t.Refused):t.storage_redirect(SimpleNamespace(status_code=302,headers={'Location':'http://example.invalid/file?dummy'}))
    def test_missing_capability(self):
        with self.assertRaises(t.Refused):t.validate_url('https://example.invalid/file')
    def test_shallow_reads(self):
        buf=io.BytesIO(self.data);res=hashlib.sha256();r=t.transfer(lambda n:buf.read(min(n,13)),res.update,self.size,self.sha);self.assertEqual(res.hexdigest(),self.sha);self.assertEqual(r['max_chunk'],13)
