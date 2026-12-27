import torch
from cpu_sentiment.research_scope_probe import generated, specification, spell, summarize


def test_synthetic_labels_and_same_word_multisets():
    rows,pairs=generated()
    assert len(rows)==192 and len({row.text for row in rows})==192
    assert specification()['pairs']==96
    for *_,(i,j) in pairs:
        assert rows[i].label==1 and rows[j].label==0
        assert spell(rows[i].text)==spell(rows[j].text)
    z=torch.tensor([[0.,1.] if row.label else [1.,0.] for row in rows])
    result=summarize(z,pairs)['overall']
    assert result==dict(pairs=96,both_correct=96,single_correct=192,orientation_correct=96)
