"""Post-training development-only diagnostic; never changes candidate selection."""
import argparse
import sys
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from expert_model import ExpertTransformer, pack
HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/'phrase_set_transformer_v1'))
import train as helpers
from prepare import read, save, sha

p = argparse.ArgumentParser()
p.add_argument('--run', type=Path, required=True)
p.add_argument('--parent', type=Path, required=True)
a = p.parse_args()
freeze = read(a.run/'freeze.json'); candidates = read(a.run/'results.json')['candidates']
assert len(candidates) == 5
torch.set_num_threads(2); torch.set_num_interop_threads(1)
torch.backends.mha.set_fastpath_enabled(False)
assert torch.cuda.is_available(); torch.cuda.set_per_process_memory_fraction(.30)
c = helpers.Corpus(a.parent/'data'); report = {}
for row in candidates:
    if row['experts'] != 2: continue
    assert sha(Path(row['file'])) == row['weights_sha256']
    model = ExpertTransformer(freeze['arch'], 2).cuda()
    model.load_state_dict(load_file(row['file'])); model.eval()
    report[row['name']] = {}
    for domain in ('sst','imdb'):
        lo, hi = c.info['groups'][domain+'_dev']
        logits = []; scores = []; gates = []
        with torch.inference_mode():
            for ix in helpers.batches(c, range(lo,hi), 16384):
                z, s, r = model(pack([c.seq(i) for i in ix], 'cuda'), details=True)
                logits.extend(z.cpu().tolist()); scores.extend(s.cpu().tolist()); gates.extend(r.softmax(-1).cpu().tolist())
        z = np.array(logits); s = np.array(scores); g = np.array(gates); y = c.y[lo:hi]
        assert int(((z>0)==y).sum()) == row['validation'][domain]['correct']
        np.savez_compressed(a.run/f"routing-{row['name']}-{domain}.npz", logits=z, expert_logits=s, gates=g, labels=y)
        report[row['name']][domain] = dict(n=len(y), mixture_correct=int(((z>0)==y).sum()),
            expert_correct=[int(((s[:,i]>0)==y).sum()) for i in range(2)],
            mean_gate=g.mean(0).tolist(), expert_disagreement=int(((s[:,0]>0)!=(s[:,1]>0)).sum()),
            routing_domain_correct=int((g.argmax(1)==(0 if domain=='sst' else 1)).sum()))
save(a.run/'routing-audit.json', dict(development_only=True, used_for_selection=False, results=report))
print(report)
