"""Check that expert initialization preserves the parent and padding semantics."""
import torch
from base_model import PhraseTransformer, pack
from expert_model import ExpertTransformer
from patterns import generate

torch.set_num_threads(1)
torch.backends.mha.set_fastpath_enabled(False)
torch.manual_seed(7)
arch = dict(vocab_size=100, embedding=8, width=16, heads=2, queries=3, layers=1, dropout=0.)
parent = PhraseTransformer(**arch).eval()
ids = pack([[1, 2, 3], [4, 5]], 'cpu')
for count in (1, 2):
    model = ExpertTransformer(arch, count).eval()
    model.load_parent(parent.state_dict())
    torch.testing.assert_close(model(ids), parent(ids), rtol=0, atol=1e-7)
    torch.testing.assert_close(model(torch.nn.functional.pad(ids, (0, 4))), model(ids))
    z, scores, routing = model(ids, details=True)
    assert scores.shape == routing.shape == (2, count)
    z.sum().backward()
    assert all(head[0].weight.grad.abs().sum() > 0 for head in model.experts)
    assert model.words.weight.grad.abs().sum() > 0
    assert not any('teacher' in key or 'aux' in key for key in model.state_dict())
rows = generate(train_n=100, heldout_n=100)
assert set(r['text'] for r in rows['train']).isdisjoint(r['text'] for r in rows['heldout'])
for split in rows.values():
    assert sum(r['label'] for r in split) == 50
    assert all(not r['text'].endswith(('in short,', ';')) for r in split)
print('Expert parent-equivalence, padding, gradients, and pattern split checks passed')
