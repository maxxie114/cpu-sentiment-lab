"""Check teacher-free forward pass, permutation invariance and padding masks."""
import torch
from model import PhraseTransformer,pack
from tokenizer import encode

def main():
 torch.set_num_threads(2);torch.manual_seed(7);torch.backends.mha.set_fastpath_enabled(False)
 m=PhraseTransformer(vocab_size=100,embedding=16,width=32,heads=4,queries=4,layers=2).eval()
 a=m(pack([[1,3,5],[2,9]],'cpu'))
 b=m(pack([[5,1,3],[9,2]],'cpu'))
 torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-6)
 single=m(pack([[1,3,5]],'cpu'));torch.testing.assert_close(a[:1],single,atol=2e-6,rtol=2e-6)
 a.square().sum().backward()
 assert m.words.weight.grad[1].abs().sum()>0 and m.attention.in_proj_weight.grad.abs().sum()>0
 assert not any('teacher' in k or 'aux' in k for k in m.state_dict())
 assert encode('not good!',{'not':0,'NEG_good':1,'not NEG_good':2,'!':3})==[1,2,3,4]
 assert encode('unseen',{})==[1]
 print('Permutation, padding, neural-gradient and teacher-free-state checks passed')
if __name__=='__main__':main()
