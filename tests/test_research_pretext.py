"""Offline corruption and initialization tests."""
import torch
from cpu_sentiment.research_pretext import candidate_table,corrupt,model_init,pretext_objective


class FixtureTok:
    all_special_ids=[0,1,2]
    def get_vocab(self):return {'[PAD]':0,'[CLS]':1,'[SEP]':2,'foo':3,'bar':4,'##a':5,'##b':6}


def test_frequency_matched_candidate_table_and_special_tokens_are_untouched():
    p=[[1,3,4,5,6,2],[1,3,4,5,6,2]]
    table=candidate_table(p,FixtureTok(),dict(seed=1,replacement_candidates=16),7)
    assert set(table[3].tolist())<= {3,4}
    assert set(table[5].tolist())<= {5,6}
    inp=torch.tensor([[1,3,4,5,6,2,0]]);mask=inp.ne(0)
    z,c=corrupt(inp,mask,table,1.0,torch.Generator().manual_seed(1))
    assert torch.equal(z[:,[0,5,6]],inp[:,[0,5,6]])
    assert torch.equal(c,z.ne(inp) & mask)


def test_pretext_only_backpropagates_into_encoder_and_detector():
    cfg=dict(seed=9,replacement_rate=1.0,replacement_candidates=4); a=dict(vocab_size=7,width=8,layers=2,heads=2,max_len=8,dropout=.1)
    m=model_init(cfg,a);m2=model_init(cfg,a)
    assert all(torch.equal(v,m2.state_dict()[k]) for k,v in m.state_dict().items())
    ids=torch.tensor([[1,3,4,5,6,2]]);mask=ids.ne(0); tab=torch.arange(7)[:,None].repeat(1,4);tab[3]=4;tab[5]=6
    head=torch.nn.Linear(8,1);loss,*_=pretext_objective(m,head,ids,mask,tab,cfg,torch.Generator().manual_seed(2));loss.backward()
    assert head.weight.grad is not None and m.tokens.weight.grad is not None
    assert all(p.grad is None for p in m.classifier.parameters())


def test_confidence_sampler_matches_polarity_and_length_strata():
    import numpy as np
    from cpu_sentiment.data import Row
    from cpu_sentiment.research_confidence import selections

    scores=np.array([-1.,-2.,-3.,-4.,1.,2.,3.,4.,5.,6.]); rows=[Row(str(i),'fixture',0) for i in range(len(scores))]
    seqs=[[7]*n for n in [10,10,21,21,10,10,21,21,40,40]]
    arms,s=selections(rows,seqs,scores,dict(seed=8,sample_fraction=.5,length_bins=[16,32]))
    assert len(arms[0])==len(arms[1])==5
    assert arms[1]==[1,3,5,7,9]
    assert all(v['high_mean_abs_margin']>=v['random_mean_abs_margin'] for v in s)


def test_gold_tree_polarity_flip_and_matched_permutation():
    from cpu_sentiment.research_tree_audit import parse,pairs
    from cpu_sentiment.research_tree_pair import permutation
    tr=parse('(4 (0 (0 not) (2 great)) (4 (4 still) (4 succeeds)))')
    assert tr.label==4 and tr.words==('not','great','still','succeeds')
    z=pairs(tr,dict(min_child_tokens=2,max_parent_tokens=8,max_pairs_per_root=3))
    assert len(z)==1 and z[0][1].words==('not','great') and z[0][1].label==0
    p=[(str(j),'p','c',4,0) for j in range(4)]+[(str(j),'p','c',0,4) for j in range(4)]
    q=permutation(p,12); assert sorted(q.tolist())==list(range(8))
    assert all(p[i][0]!=p[j][0] and p[i][4]==p[j][4] for i,j in enumerate(q))
