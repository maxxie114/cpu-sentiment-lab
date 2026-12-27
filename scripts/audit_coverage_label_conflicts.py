"""Post-run exact-key label-conflict audit within eligible SST training roots."""
from collections import Counter,defaultdict,deque
from pathlib import Path
from cpu_sentiment import composition_data as tree,phrase_target_data as prior,phrase_coverage_cache as cache
from cpu_sentiment.data import canonical,sha256
from cpu_sentiment.repr_data import inputs
from cpu_sentiment.research_ordinal import read_fine_train
from cpu_sentiment.research_tree_audit import parse
from cpu_sentiment.scratch_data import key
from cpu_sentiment.util import cpu,get_json,put_json


def main():
    cpu(1);r=Path('..');data=r/'data';base=r/'candidate';ta=r/'tree-data/tree-a.txt';tb=r/'tree-data/tree-b.txt';config=Path('configs/repr-prespecified.json')
    tree.validate_inputs(data,base,ta,tb,config)
    allold,old_audit=prior.prepare(data,base,ta,tb,config)
    if old_audit['selected_sha256']!=cache.train.SELECTION_HASH:raise ValueError('Archived cohort mismatch')
    class A:out=r/'coverage-run'
    cohorts=cache.read_cohorts(A());sets={'old1206':{key(x.text) for x in allold},'old1205':{key(x.text) for x in cohorts['old']},'broad1205':{key(x.text) for x in cohorts['broad']}}
    targets=set().union(*sets.values());fine=read_fine_train(data/'sst/stsa.fine.train')
    _,roots,internal,dev,_,_=inputs(data,get_json(config));allowed={x.id for x in roots};held={key(x.text) for x in internal+dev}
    for p in (data/'sst/stsa.fine.dev',data/'sst/stsa.binary.dev'):held.update(key(x.split(maxsplit=1)[1]) for x in p.read_text().splitlines())
    counts=Counter((key(text),grade) for _,text,grade in fine);lookup=defaultdict(deque)
    for rid,text,grade in fine:lookup[(canonical(text),grade)].append(rid)
    grades=defaultdict(set);matched=0;eligible=0
    for line in ta.read_text().splitlines():
        n=parse(line);k=key(' '.join(n.words));q=lookup[(canonical(' '.join(n.words)),n.label)]
        if not q:raise ValueError('Unmatched train tree')
        rid=q.popleft();matched+=1
        if counts[(k,n.label)]!=1 or rid not in allowed or k in held:continue
        eligible+=1
        def visit(x):
            k=key(' '.join(x.words))
            if k in targets:grades[k].add(x.label)
            for child in x.children:visit(child)
        visit(n)
    if matched!=8544 or any(lookup.values()):raise ValueError('Train root multiset mismatch')
    results={}
    for name,keys in sets.items():
        c=Counter()
        for k in keys:
            g=grades[k];kinds={0 if x<2 else 1 if x>2 else 2 for x in g}
            if not kinds:c['no_observed_occurrences']+=1
            elif 2 in kinds:c['includes_neutral']+=1
            elif len(kinds)>1:c['opposing_binary_polarities']+=1
            else:c['single_binary_polarity']+=1
        results[name]=dict(sorted(c.items()))
    audit={'stage':'post-fit post-freeze post-dev, model-free diagnostic','scope':'exact normalized selected keys across eligible historical train-root trees only',
           'matched_train_trees':matched,'eligible_train_trees':eligible,'cohorts':results,'original_test_opened':False,
           'note':'Old cohort was filtered for conflicts only among selected triple endpoints; broad cohort was screened across eligible train-root trees. Neutral and opposing-polarity group counts are exclusive. This is a cohort-selection difference, not evidence of causation.'}
    out=r/'coverage-run/postfit-label-conflict-audit.json'
    if out.exists():
        if get_json(out)!=audit:raise ValueError('Existing audit differs')
    else:put_json(out,audit)
    import json;print(json.dumps(audit,indent=2));print('audit_sha256',sha256(out))
if __name__=='__main__':main()
