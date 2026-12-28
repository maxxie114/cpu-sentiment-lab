import unittest
import torch
from model import ARCH,ReviewTransformer,pack

class FullReviewTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.manual_seed(7);torch.backends.mha.set_fastpath_enabled(False)
    def test_all_tokens_survive_chunking(self):
        seq=list(range(104,2104));ids,mask,counts=pack([seq,[209]],'cpu')
        restored=[]
        for i in range(counts[0]):restored.extend(ids[i][mask[i]].tolist()[1:-1])
        self.assertEqual(restored,seq);self.assertEqual(counts,[16,1])
    def test_prediction_ignores_batch_padding(self):
        m=ReviewTransformer(**ARCH).eval();one=list(range(104,184));long=list(range(104,704))
        with torch.no_grad():a=m(*pack([one],'cpu'))[0];b=m(*pack([one,long],'cpu'))[0]
        self.assertTrue(torch.allclose(a,b,atol=1e-5,rtol=1e-5))
    def test_final_chunk_has_gradient(self):
        m=ReviewTransformer(**ARCH).eval();seq=[110]*270+[29999]
        m(*pack([seq],'cpu')).sum().backward()
        self.assertGreater(m.words.weight.grad[29999].abs().sum().item(),0)
if __name__=='__main__':unittest.main()
